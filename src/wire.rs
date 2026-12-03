//! Length-prefixed protobuf framing for the P0 registration wire, plus a small
//! blocking `Client`. The real sandbox client is Go (in nvproxy); this `Client`
//! backs the synthetic loadgen and the end-to-end tests — one connection == one
//! sandbox/group.

use crate::proto::{self, envelope::Msg};
use crate::types::GroupId;
use prost::Message;
use std::io::{self, BufReader, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;

/// Sanity cap on one registration frame.
pub const MAX_FRAME: usize = 1 << 20;

pub fn envelope(msg: Msg) -> proto::Envelope {
    proto::Envelope { msg: Some(msg) }
}

pub fn write_frame<W: Write>(w: &mut W, env: &proto::Envelope) -> io::Result<()> {
    let buf = env.encode_to_vec();
    w.write_all(&(buf.len() as u32).to_le_bytes())?;
    w.write_all(&buf)?;
    w.flush()
}

pub fn read_frame<R: Read>(r: &mut R) -> io::Result<Option<proto::Envelope>> {
    let mut len = [0u8; 4];
    match r.read_exact(&mut len) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let n = u32::from_le_bytes(len) as usize;
    if n > MAX_FRAME {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "frame too large"));
    }
    let mut buf = vec![0u8; n];
    r.read_exact(&mut buf)?;
    proto::Envelope::decode(&buf[..])
        .map(Some)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

pub struct Client {
    writer: UnixStream,
    reader: BufReader<UnixStream>,
}

impl Client {
    pub fn connect<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let s = UnixStream::connect(path)?;
        let reader = BufReader::new(s.try_clone()?);
        Ok(Client { writer: s, reader })
    }

    /// Send a `Hello` and return the `HelloAck`.
    pub fn hello(&mut self, h: proto::Hello) -> io::Result<proto::HelloAck> {
        write_frame(&mut self.writer, &envelope(Msg::Hello(h)))?;
        match read_frame(&mut self.reader)? {
            Some(proto::Envelope { msg: Some(Msg::HelloAck(a)) }) => Ok(a),
            other => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("expected HelloAck, got {other:?}"),
            )),
        }
    }

    pub fn update(&mut self, u: proto::Update) -> io::Result<()> {
        write_frame(&mut self.writer, &envelope(Msg::Update(u)))
    }

    pub fn goodbye(&mut self, group: GroupId) -> io::Result<()> {
        write_frame(&mut self.writer, &envelope(Msg::Goodbye(proto::Goodbye { group_id: group })))
    }
}
