//! `echo/1`: a test-only purpose (base Revision 3.1). Each frame is written
//! back as it is read. The context must equal the entry's `context_match`.
//! Registered only by `nodea-node --p2p-test`; the desktop app never does.

use crate::allow::AllowEntry;
use crate::codes;
use crate::links::{BoxFuture, PeerStream, StreamHandler};
use nodea_proto::StreamHeader;

pub const PURPOSE: &str = "echo/1";

pub struct Echo;

impl StreamHandler for Echo {
    fn check(&self, entry: Option<&AllowEntry>, header: &StreamHeader) -> Result<(), u32> {
        match entry {
            Some(e) if e.context_match == header.context => Ok(()),
            _ => Err(codes::SCOPE_REFUSED),
        }
    }

    fn serve<'a>(&'a self, stream: &'a mut PeerStream) -> BoxFuture<'a> {
        Box::pin(async move {
            while let Ok(Some(frame)) = stream.read_frame().await {
                if stream.write_frame(&frame).await.is_err() {
                    return;
                }
            }
        })
    }
}
