//! The thread that owns a loaded model's one llama context.
//!
//! A context is allocated at load and kept for as long as the model is, unless
//! it is resized: its KV cache is reserved up front, so the context the node
//! reports is one it really holds. A resize frees the context and allocates
//! one of the new size, between two requests; the weights stay loaded, and
//! the new context starts with an empty cache.
//! llama.cpp contexts are not `Send` and borrow their model, so the context
//! lives on its own thread, which runs requests one after another.

use super::logits_source::WholeModel;
use super::Inner;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc;
use std::sync::Arc;
use std::thread::JoinHandle;

type Job = Box<dyn for<'m> FnOnce(&mut WholeModel<'m>) + Send>;

enum Message {
    Run(Job),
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
                let mut whole = match WholeModel::new(&inner, inner.n_ctx()) {
                    Ok(whole) => {
                        let _ = ready_tx.send(Ok(()));
                        Some(whole)
                    }
                    Err(error) => {
                        let _ = ready_tx.send(Err(error));
                        return;
                    }
                };
                for message in queue {
                    match message {
                        Message::Run(job) => {
                            // With no context (a resize that could not
                            // allocate one) the job drops and its caller sees
                            // the closed reply.
                            if let Some(whole) = whole.as_mut() {
                                // A panicking request must not take the model
                                // down with it: its caller sees the dropped
                                // reply, and the next request starts from an
                                // empty cache, since this one's is not trusted.
                                if catch_unwind(AssertUnwindSafe(|| job(&mut *whole))).is_err() {
                                    whole.forget();
                                }
                            }
                        }
                        Message::Resize(n_ctx, reply) => {
                            let _ = reply.send(resize(&inner, &mut whole, n_ctx));
                        }
                    }
                }
                // `whole` (the context) drops here, before this thread's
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

    /// Queue `job` to run on the context. The returned receiver yields its
    /// result, or closes if the job panicked.
    pub(super) fn submit<R, F>(&self, job: F) -> Result<tokio::sync::oneshot::Receiver<R>, String>
    where
        R: Send + 'static,
        F: for<'m> FnOnce(&mut WholeModel<'m>) -> R + Send + 'static,
    {
        let (reply, result) = tokio::sync::oneshot::channel();
        let job: Job = Box::new(move |whole: &mut WholeModel<'_>| {
            let _ = reply.send(job(whole));
        });
        self.send(Message::Run(job))?;
        Ok(result)
    }

    /// Rebuild the context at `n_ctx` tokens once the queued requests are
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
/// old size is tried again so the model keeps serving.
fn resize<'m>(
    inner: &'m Inner,
    whole: &mut Option<WholeModel<'m>>,
    n_ctx: u32,
) -> Result<(), String> {
    let previous = inner.n_ctx();
    whole.take();
    match WholeModel::new(inner, n_ctx) {
        Ok(resized) => {
            *whole = Some(resized);
            inner.set_n_ctx(n_ctx);
            Ok(())
        }
        Err(error) => {
            *whole = WholeModel::new(inner, previous).ok();
            if whole.is_none() {
                inner.set_n_ctx(0);
            }
            Err(format!(
                "Could not resize the context to {n_ctx} tokens: {error}"
            ))
        }
    }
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
