//! Length-prefixed frames on a link stream (§5.2): a 4-byte big-endian length
//! then the payload. The header and accept frames are protobuf; purpose frames
//! are whatever the purpose defines.

use crate::codes;
use prost::Message;
use std::io;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

/// Largest `StreamHeader` or `StreamAccept` frame.
pub const HEADER_MAX: usize = 16 * 1024;
/// Default largest purpose frame, sized for project 1's stage frames.
pub const DEFAULT_PURPOSE_MAX: usize = 16 * 1024 * 1024;

#[derive(Debug)]
pub enum FrameError {
    /// The length prefix was above the limit; nothing of the payload was read.
    TooLarge(usize),
    /// The stream ended before or inside a frame.
    Closed,
    Io(io::Error),
    Decode(prost::DecodeError),
}

impl FrameError {
    /// The §5.2 code a reader resets the stream with.
    pub fn code(&self) -> u32 {
        match self {
            FrameError::TooLarge(_) => codes::FRAME_TOO_LARGE,
            _ => codes::CANCELLED,
        }
    }
}

impl std::fmt::Display for FrameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FrameError::TooLarge(n) => write!(f, "frame of {n} bytes is above the limit"),
            FrameError::Closed => write!(f, "stream closed"),
            FrameError::Io(e) => write!(f, "{e}"),
            FrameError::Decode(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for FrameError {}

pub async fn write_frame<W: AsyncWrite + Unpin>(w: &mut W, payload: &[u8]) -> io::Result<()> {
    let len = u32::try_from(payload.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "frame above 4 GiB"))?;
    w.write_all(&len.to_be_bytes()).await?;
    w.write_all(payload).await
}

/// Read one frame of at most `max` bytes. `Ok(None)` when the stream ended
/// cleanly before a frame started.
pub async fn read_frame<R: AsyncRead + Unpin>(
    r: &mut R,
    max: usize,
) -> Result<Option<Vec<u8>>, FrameError> {
    let mut len = [0u8; 4];
    match r.read_exact(&mut len[..1]).await {
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(FrameError::Io(e)),
    }
    read_exact(r, &mut len[1..]).await?;
    let len = u32::from_be_bytes(len) as usize;
    if len > max {
        return Err(FrameError::TooLarge(len));
    }
    let mut payload = vec![0u8; len];
    read_exact(r, &mut payload).await?;
    Ok(Some(payload))
}

async fn read_exact<R: AsyncRead + Unpin>(r: &mut R, buf: &mut [u8]) -> Result<(), FrameError> {
    match r.read_exact(buf).await {
        Ok(_) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Err(FrameError::Closed),
        Err(e) => Err(FrameError::Io(e)),
    }
}

pub async fn write_msg<W: AsyncWrite + Unpin, M: Message>(w: &mut W, msg: &M) -> io::Result<()> {
    write_frame(w, &msg.encode_to_vec()).await
}

pub async fn read_msg<R: AsyncRead + Unpin, M: Message + Default>(
    r: &mut R,
    max: usize,
) -> Result<M, FrameError> {
    let frame = read_frame(r, max).await?.ok_or(FrameError::Closed)?;
    M::decode(frame.as_slice()).map_err(FrameError::Decode)
}

/// The code a peer stopped or reset a link stream with, from the io error a
/// read or write returned.
pub fn stream_code(e: &io::Error) -> Option<u32> {
    let inner = e.get_ref()?;
    if let Some(quinn::WriteError::Stopped(code)) = inner.downcast_ref::<quinn::WriteError>() {
        return u32::try_from(code.into_inner()).ok();
    }
    if let Some(quinn::ReadError::Reset(code)) = inner.downcast_ref::<quinn::ReadError>() {
        return u32::try_from(code.into_inner()).ok();
    }
    None
}

/// The code a peer closed the whole connection with, from the io error a read
/// or write on one of its streams returned. A withdrawal resets the stream and
/// then closes the connection, both with `withdrawn` (§5.3), and the close can
/// arrive first: then this, not `stream_code`, carries the reason.
pub fn close_code(e: &io::Error) -> Option<u32> {
    let inner = e.get_ref()?;
    let lost = if let Some(quinn::ReadError::ConnectionLost(lost)) = inner.downcast_ref() {
        lost
    } else if let Some(quinn::WriteError::ConnectionLost(lost)) = inner.downcast_ref() {
        lost
    } else {
        return None;
    };
    match lost {
        quinn::ConnectionError::ApplicationClosed(close) => {
            u32::try_from(close.error_code.into_inner()).ok()
        }
        _ => None,
    }
}

/// Read a frame from a link stream, resetting the stream with
/// `frame_too_large` when the peer announced more than `max` (§5.2).
pub async fn read_link_frame(
    recv: &mut quinn::RecvStream,
    max: usize,
) -> Result<Option<Vec<u8>>, FrameError> {
    let result = read_frame(recv, max).await;
    if let Err(FrameError::TooLarge(_)) = result {
        let _ = recv.stop(codes::varint(codes::FRAME_TOO_LARGE));
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use nodea_proto::StreamAccept;

    fn closed_with(code: u32) -> quinn::ConnectionError {
        quinn::ConnectionError::ApplicationClosed(quinn::ApplicationClose {
            error_code: codes::varint(code),
            reason: bytes::Bytes::from_static(b"withdrawn"),
        })
    }

    #[test]
    fn close_code_reads_the_code_the_peer_closed_the_connection_with() {
        // A withdrawal resets the stream, then closes the connection; when the
        // close arrives first, a read or write sees only the close (§5.3).
        let read = io::Error::from(quinn::ReadError::ConnectionLost(closed_with(
            codes::WITHDRAWN,
        )));
        assert_eq!(stream_code(&read), None);
        assert_eq!(close_code(&read), Some(codes::WITHDRAWN));
        let write = io::Error::from(quinn::WriteError::ConnectionLost(closed_with(
            codes::WITHDRAWN,
        )));
        assert_eq!(close_code(&write), Some(codes::WITHDRAWN));
    }

    #[test]
    fn close_code_is_none_for_a_reset_or_a_connection_that_timed_out() {
        let reset = io::Error::from(quinn::ReadError::Reset(codes::varint(codes::WITHDRAWN)));
        assert_eq!(close_code(&reset), None);
        assert_eq!(stream_code(&reset), Some(codes::WITHDRAWN));
        let timed_out = io::Error::from(quinn::ReadError::ConnectionLost(
            quinn::ConnectionError::TimedOut,
        ));
        assert_eq!(close_code(&timed_out), None);
        assert_eq!(close_code(&io::Error::other("plain")), None);
    }

    #[tokio::test]
    async fn round_trip() {
        let (mut a, mut b) = tokio::io::duplex(1 << 16);
        write_frame(&mut a, b"hello").await.unwrap();
        write_frame(&mut a, b"").await.unwrap();
        drop(a);
        assert_eq!(read_frame(&mut b, 16).await.unwrap().unwrap(), b"hello");
        assert_eq!(read_frame(&mut b, 16).await.unwrap().unwrap(), b"");
        assert!(read_frame(&mut b, 16).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn an_oversized_prefix_is_refused_before_reading_the_payload() {
        let (mut a, mut b) = tokio::io::duplex(1 << 16);
        a.write_all(&(1u32 << 30).to_be_bytes()).await.unwrap();
        match read_frame(&mut b, HEADER_MAX).await {
            Err(e @ FrameError::TooLarge(_)) => assert_eq!(e.code(), codes::FRAME_TOO_LARGE),
            other => panic!("expected TooLarge, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn a_truncated_frame_is_closed() {
        let (mut a, mut b) = tokio::io::duplex(1 << 16);
        a.write_all(&10u32.to_be_bytes()).await.unwrap();
        a.write_all(b"abc").await.unwrap();
        drop(a);
        assert!(matches!(
            read_frame(&mut b, 16).await,
            Err(FrameError::Closed)
        ));
    }

    #[tokio::test]
    async fn messages() {
        let (mut a, mut b) = tokio::io::duplex(1 << 16);
        let accept = StreamAccept {
            ok: false,
            error: codes::SCOPE_REFUSED,
            message: "x".into(),
        };
        write_msg(&mut a, &accept).await.unwrap();
        let got: StreamAccept = read_msg(&mut b, HEADER_MAX).await.unwrap();
        assert_eq!(got, accept);
    }
}
