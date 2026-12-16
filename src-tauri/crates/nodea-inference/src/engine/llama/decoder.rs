//! The thread that owns a loaded model's one llama context.
//!
//! A context is allocated once, at load, and kept for as long as the model is:
//! its KV cache is reserved up front, so the context the node reports is one it
//! really holds, and a request can reuse what the previous one left in it.
//! llama.cpp contexts are not `Send` and borrow their model, so the context
//! lives on its own thread, which runs requests one after another.

use super::logits_source::WholeModel;
use super::Inner;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc;
use std::sync::Arc;
use std::thread::JoinHandle;

type Job = Box<dyn for<'m> FnOnce(&mut WholeModel<'m>) + Send>;

pub(super) struct Decoder {
    jobs: Option<mpsc::Sender<Job>>,
    thread: Option<JoinHandle<()>>,
}

impl Decoder {
    /// Start the thread and allocate the context on it. Fails, with nothing
    /// left running, when the context cannot be allocated.
    pub(super) fn start(inner: Arc<Inner>) -> Result<Self, String> {
        let (jobs, queue) = mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
        let thread = std::thread::Builder::new()
            .name("nodea-decoder".to_string())
            .spawn(move || {
                let mut whole = match WholeModel::new(&inner) {
                    Ok(whole) => {
                        let _ = ready_tx.send(Ok(()));
                        whole
                    }
                    Err(error) => {
                        let _ = ready_tx.send(Err(error));
                        return;
                    }
                };
                for job in queue {
                    // A panicking request must not take the model down with
                    // it: its caller sees the dropped reply, the next request
                    // starts from a cleared cache as every request does.
                    let _ = catch_unwind(AssertUnwindSafe(|| job(&mut whole)));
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
        self.jobs
            .as_ref()
            .ok_or("The decoder has stopped")?
            .send(job)
            .map_err(|_| "The decoder has stopped".to_string())?;
        Ok(result)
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
