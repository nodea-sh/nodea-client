//! The thread that owns a loaded model's one llama context.
//!
//! A context is allocated at load and kept for as long as the model is, unless
//! it is resized: its KV cache is reserved up front, so the context the node
//! reports is one it really holds. A resize frees the context and allocates
//! one of the new size once no request is running; the weights stay loaded,
//! and the new context starts with an empty cache.
//! llama.cpp contexts are not `Send` and borrow their model, so the context
//! lives on its own thread, whose lane scheduler (`lanes`) runs up to the
//! model's lane count of requests at once.

use super::lanes::{Request, Scheduler};
use super::Inner;
use std::sync::mpsc;
use std::sync::Arc;
use std::thread::JoinHandle;

enum Message {
    Generate(Box<Request>),
    /// Rebuild the context at this many tokens.
    Resize(u32, tokio::sync::oneshot::Sender<Result<(), String>>),
}

pub(super) struct Decoder {
    jobs: Option<mpsc::Sender<Message>>,
    thread: Option<JoinHandle<()>>,
}

impl Decoder {
    /// Start the thread and allocate the context on it. Fails, with nothing
    /// left running, when the context cannot be allocated.
    pub(super) fn start(inner: Arc<Inner>) -> Result<Self, String> {
        let (jobs, queue) = mpsc::channel::<Message>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
        let thread = std::thread::Builder::new()
            .name("nodea-decoder".to_string())
            .spawn(move || {
                let mut scheduler = match Scheduler::new(&inner, inner.n_ctx()) {
                    Ok(scheduler) => {
                        let _ = ready_tx.send(Ok(()));
                        Some(scheduler)
                    }
                    Err(error) => {
                        let _ = ready_tx.send(Err(error));
                        return;
                    }
                };
                let mut resize_to: Option<(u32, tokio::sync::oneshot::Sender<_>)> = None;
                loop {
                    let busy = scheduler.as_ref().is_some_and(|s| !s.idle());
                    // Wait for work when there is none; otherwise take what
                    // has arrived and go on stepping.
                    let message = if busy || resize_to.is_some() {
                        queue.try_recv().ok()
                    } else {
                        queue.recv().ok()
                    };
                    match message {
                        Some(Message::Generate(req)) => match scheduler.as_mut() {
                            Some(scheduler) => scheduler.enqueue(*req),
                            // With no context (a resize that could not
                            // allocate one) the request drops and its
                            // caller sees the closed reply.
                            None => drop(req),
                        },
                        Some(Message::Resize(n_ctx, reply)) => resize_to = Some((n_ctx, reply)),
                        // The model is going away and nothing is left to do.
                        None if !busy && resize_to.is_none() => break,
                        None => {}
                    }
                    // A resize waits for the running requests, and starts
                    // no new ones meanwhile.
                    let running = scheduler.as_ref().is_some_and(|s| s.running());
                    if !running {
                        if let Some((n_ctx, reply)) = resize_to.take() {
                            let _ = reply.send(resize(&inner, &mut scheduler, n_ctx));
                            continue;
                        }
                    }
                    if let Some(scheduler) = scheduler.as_mut() {
                        if !scheduler.idle() {
                            scheduler.tick(resize_to.is_none());
                        }
                    }
                }
                if let Some(scheduler) = scheduler.as_mut() {
                    scheduler.drain_queue("The model was unloaded");
                }
                // `scheduler` (the context) drops here, before this thread's
                // reference to the model it borrows.
            })
            .map_err(|e| format!("Could not start the decoder thread: {e}"))?;

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                jobs: Some(jobs),
                thread: Some(thread),
            }),
            Ok(Err(error)) => {
                let _ = thread.join();
                Err(error)
            }
            Err(_) => {
                let _ = thread.join();
                Err("The decoder thread stopped while allocating the context".to_string())
            }
        }
    }

    /// Hand `req` to the scheduler; its reply says how it ended.
    pub(super) fn generate(&self, req: Request) -> Result<(), String> {
        self.send(Message::Generate(Box::new(req)))
    }

    /// Rebuild the context at `n_ctx` tokens once the running requests are
    /// done. On failure the old size is restored if it can be.
    pub(super) async fn resize(&self, n_ctx: u32) -> Result<(), String> {
        let (reply, result) = tokio::sync::oneshot::channel();
        self.send(Message::Resize(n_ctx, reply))?;
        result
            .await
            .map_err(|_| "The decoder stopped while resizing the context".to_string())?
    }

    fn send(&self, message: Message) -> Result<(), String> {
        self.jobs
            .as_ref()
            .ok_or("The decoder has stopped")?
            .send(message)
            .map_err(|_| "The decoder has stopped".to_string())
    }
}

/// Free the context, then allocate one of `n_ctx` tokens: freeing first
/// means the two are never held at once. If the new one cannot be had, the
/// old size is tried again so the model keeps serving. Requests still queued
/// move to the new context.
fn resize<'m>(
    inner: &'m Inner,
    scheduler: &mut Option<Scheduler<'m>>,
    n_ctx: u32,
) -> Result<(), String> {
    let previous = inner.n_ctx();
    let queued = scheduler
        .as_mut()
        .map(Scheduler::take_queue)
        .unwrap_or_default();
    scheduler.take();
    let result = match Scheduler::new(inner, n_ctx) {
        Ok(resized) => {
            *scheduler = Some(resized);
            inner.set_n_ctx(n_ctx);
            Ok(())
        }
        Err(error) => {
            *scheduler = Scheduler::new(inner, previous).ok();
            if scheduler.is_none() {
                inner.set_n_ctx(0);
            }
            Err(format!(
                "Could not resize the context to {n_ctx} tokens: {error}"
            ))
        }
    };
    if let Some(scheduler) = scheduler.as_mut() {
        for req in queued {
            scheduler.enqueue(req);
        }
    }
    result
}

impl Drop for Decoder {
    /// Free the context before the model is unloaded: closing the queue ends
    /// the thread once any running request is done.
    fn drop(&mut self) {
        self.jobs.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
