// SPDX-License-Identifier: BSD-3-Clause

//! The socket between a loader and a worker.
//!
//! Both sides send messages with a kind, a number and some bytes. A message can carry files, which the
//! system hands over. The loader never waits while it sends, because the worker may wait for it at the same
//! time: what does not fit into the socket goes out later.

use std::collections::VecDeque;
use std::io::{Error, ErrorKind, Result};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::time::Duration;

/// How many files go with one call of the system, which has a limit.
const FILES_PER_CALL: usize = 32;

/// The bytes before those of the message: its kind, the number of files, its number and its length.
const HEADER: usize = 24;

/// Lets a small batch and some orders wait in the socket.
static BUFFER: libc::c_int = 1 << 19;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Kind {
    /// The loader wants a batch.
    Order,
    /// The loader begins again with the dataset.
    Restart,
    /// A batch.
    Batch,
    /// The worker has an exception in the place of a batch.
    Failure,
    /// The worker has no more items.
    End,
}

impl Kind {
    fn from_number(number: u32) -> Result<Kind> {
        const ALL: [Kind; 5] = [Kind::Order, Kind::Restart, Kind::Batch, Kind::Failure, Kind::End];
        ALL.get(number as usize).copied().ok_or_else(|| Error::from(ErrorKind::InvalidData))
    }
}

pub struct Message {
    pub kind: Kind,
    pub number: u64,
    pub bytes: Vec<u8>,
    pub files: Vec<OwnedFd>,
}

/// Bytes that go out with the files that belong to them.
struct Part {
    bytes: Vec<u8>,
    sent: usize,
    files: Vec<OwnedFd>,
}

/// One end of the socket. Python owns it.
pub struct Channel {
    socket: RawFd,
    outgoing: VecDeque<Part>,
    incoming: Vec<u8>,
    files: VecDeque<OwnedFd>,
    has_ended: bool,
}

fn check(result: libc::ssize_t) -> Result<usize> {
    usize::try_from(result).map_err(|_| Error::last_os_error())
}

/// The space for the numbers of the files in a call.
#[repr(align(8))]
struct Control([u8; 256]);

impl Channel {
    /// Takes one end of a pair of sockets, which must stay open as long as this.
    pub fn new(socket: RawFd, is_blocking: bool) -> Result<Channel> {
        for option in [libc::SO_SNDBUF, libc::SO_RCVBUF] {
            // SAFETY: the option has the size of an integer. The system can refuse a large buffer, and a
            // smaller one works too.
            unsafe {
                let size = size_of::<libc::c_int>() as libc::socklen_t;
                libc::setsockopt(
                    socket,
                    libc::SOL_SOCKET,
                    option,
                    (&raw const BUFFER).cast(),
                    size,
                );
            }
        }
        // SAFETY: the calls only read and change the flags of the file.
        unsafe {
            let flags = libc::fcntl(socket, libc::F_GETFL);
            let wanted =
                if is_blocking { flags & !libc::O_NONBLOCK } else { flags | libc::O_NONBLOCK };
            if flags < 0 || libc::fcntl(socket, libc::F_SETFL, wanted) < 0 {
                return Err(Error::last_os_error());
            }
        }
        Ok(Channel {
            socket,
            outgoing: VecDeque::new(),
            incoming: Vec::new(),
            files: VecDeque::new(),
            has_ended: false,
        })
    }

    pub fn socket(&self) -> RawFd {
        self.socket
    }

    /// Whether something waits to go out.
    pub fn is_sending(&self) -> bool {
        !self.outgoing.is_empty()
    }

    /// Whether the other side is gone.
    pub fn has_ended(&self) -> bool {
        self.has_ended
    }

    /// Ends the connection for both sides, also if other processes have copies of the socket.
    pub fn shut_down(&mut self) {
        self.has_ended = true;
        self.outgoing.clear();
        // SAFETY: the call takes any number of a file.
        unsafe { libc::shutdown(self.socket, libc::SHUT_RDWR) };
    }

    /// Puts a message at the end of those that go out. [`Channel::flush`] sends it.
    pub fn push(&mut self, message: Message) {
        let Message { kind, number, bytes, mut files } = message;
        let mut start = Vec::with_capacity(HEADER + bytes.len());
        start.extend((kind as u32).to_ne_bytes());
        start.extend((files.len() as u32).to_ne_bytes());
        start.extend(number.to_ne_bytes());
        start.extend((bytes.len() as u64).to_ne_bytes());
        // Every call with files needs a byte of its own. The first is the header.
        let mut others = files.split_off(files.len().min(FILES_PER_CALL));
        self.outgoing.push_back(Part { bytes: start, sent: 0, files });
        while !others.is_empty() {
            let rest = others.split_off(others.len().min(FILES_PER_CALL));
            self.outgoing.push_back(Part { bytes: vec![0], sent: 0, files: others });
            others = rest;
        }
        if !bytes.is_empty() {
            self.outgoing.push_back(Part { bytes, sent: 0, files: Vec::new() });
        }
    }

    /// Sends as much as the socket takes. Says whether everything is out.
    pub fn flush(&mut self) -> Result<bool> {
        while let Some(part) = self.outgoing.front_mut() {
            let count = match send(self.socket, &part.bytes[part.sent..], &part.files) {
                Ok(count) => count,
                Err(error) if error.kind() == ErrorKind::WouldBlock => return Ok(false),
                Err(error) => {
                    let is_gone = matches!(
                        error.kind(),
                        ErrorKind::BrokenPipe
                            | ErrorKind::ConnectionReset
                            | ErrorKind::NotConnected
                    );
                    self.has_ended |= is_gone;
                    return Err(error);
                }
            };
            part.sent += count;
            // They went with the first byte, and the system holds them for the other side.
            part.files.clear();
            if part.sent == part.bytes.len() {
                self.outgoing.pop_front();
            }
        }
        Ok(true)
    }

    /// Reads what is there, at most once. Says whether something came.
    pub fn fill(&mut self) -> Result<bool> {
        const CHUNK: usize = 1 << 18;
        let start = self.incoming.len();
        self.incoming.resize(start + CHUNK, 0);
        let result = receive(self.socket, &mut self.incoming[start..], &mut self.files);
        self.incoming.truncate(start + *result.as_ref().unwrap_or(&0));
        match result {
            Ok(0) => self.has_ended = true,
            Ok(_) => return Ok(true),
            Err(error) if error.kind() == ErrorKind::WouldBlock => {}
            Err(error) if error.kind() == ErrorKind::ConnectionReset => self.has_ended = true,
            Err(error) => return Err(error),
        }
        Ok(false)
    }

    /// The next message, if all of it is there.
    pub fn pop(&mut self) -> Result<Option<Message>> {
        let Some(header) = self.incoming.first_chunk::<HEADER>() else { return Ok(None) };
        let small = |at: usize| u32::from_ne_bytes(header[at..at + 4].try_into().unwrap());
        let large = |at: usize| u64::from_ne_bytes(header[at..at + 8].try_into().unwrap());
        let (kind, num_files, number) = (Kind::from_number(small(0))?, small(4) as usize, large(8));
        let start = HEADER + num_files.div_ceil(FILES_PER_CALL).max(1) - 1;
        let end = start + large(16) as usize;
        if self.incoming.len() < end {
            return Ok(None);
        }
        if self.files.len() < num_files {
            // The process may not open more files, so the system has dropped them.
            return Err(Error::from_raw_os_error(libc::EMFILE));
        }
        let rest = self.incoming.split_off(end);
        let mut bytes = std::mem::replace(&mut self.incoming, rest);
        bytes.drain(..start);
        let files = self.files.drain(..num_files).collect();
        Ok(Some(Message { kind, number, bytes, files }))
    }
}

/// Sends bytes, and files with the first of them.
fn send(socket: RawFd, bytes: &[u8], files: &[OwnedFd]) -> Result<usize> {
    let mut part = libc::iovec { iov_base: bytes.as_ptr().cast_mut().cast(), iov_len: bytes.len() };
    let mut control = Control([0; 256]);
    // SAFETY: a message full of zeros is one without anything. The buffer for the files is large enough
    // for `FILES_PER_CALL` of them and has the alignment of the headers in it, and all pointers live until
    // the call returns.
    unsafe {
        let mut message: libc::msghdr = std::mem::zeroed();
        message.msg_iov = &raw mut part;
        message.msg_iovlen = 1;
        if !files.is_empty() {
            let size = size_of_val(files) as libc::c_uint;
            assert!(libc::CMSG_SPACE(size) as usize <= control.0.len(), "too many files");
            message.msg_control = control.0.as_mut_ptr().cast();
            message.msg_controllen = libc::CMSG_SPACE(size) as _;
            let header = libc::CMSG_FIRSTHDR(&raw const message);
            (*header).cmsg_level = libc::SOL_SOCKET;
            (*header).cmsg_type = libc::SCM_RIGHTS;
            (*header).cmsg_len = libc::CMSG_LEN(size) as _;
            let numbers = libc::CMSG_DATA(header).cast::<RawFd>();
            for (i, file) in files.iter().enumerate() {
                numbers.add(i).write_unaligned(file.as_raw_fd());
            }
        }
        check(libc::sendmsg(socket, &raw const message, 0))
    }
}

/// Receives bytes and the files that come with them.
fn receive(socket: RawFd, bytes: &mut [u8], files: &mut VecDeque<OwnedFd>) -> Result<usize> {
    let mut part = libc::iovec { iov_base: bytes.as_mut_ptr().cast(), iov_len: bytes.len() };
    let mut control = Control([0; 256]);
    // SAFETY: as in `send`. The system has opened the files for this process, and nobody else knows their
    // numbers.
    unsafe {
        let mut message: libc::msghdr = std::mem::zeroed();
        message.msg_iov = &raw mut part;
        message.msg_iovlen = 1;
        message.msg_control = control.0.as_mut_ptr().cast();
        message.msg_controllen = control.0.len() as _;
        #[cfg(target_os = "linux")]
        let flags = libc::MSG_CMSG_CLOEXEC;
        #[cfg(not(target_os = "linux"))]
        let flags = 0;
        let count = check(libc::recvmsg(socket, &raw mut message, flags))?;
        let mut header = libc::CMSG_FIRSTHDR(&raw const message);
        while !header.is_null() {
            if (*header).cmsg_level == libc::SOL_SOCKET && (*header).cmsg_type == libc::SCM_RIGHTS {
                let size = (*header).cmsg_len as usize - libc::CMSG_LEN(0) as usize;
                let numbers = libc::CMSG_DATA(header).cast::<RawFd>();
                for i in 0..size / size_of::<RawFd>() {
                    let file = numbers.add(i).read_unaligned();
                    libc::fcntl(file, libc::F_SETFD, libc::FD_CLOEXEC);
                    files.push_back(OwnedFd::from_raw_fd(file));
                }
            }
            header = libc::CMSG_NXTHDR(&raw const message, header);
        }
        Ok(count)
    }
}

/// What to wait for with a file.
#[derive(Clone, Copy)]
pub struct Interest {
    pub file: RawFd,
    pub reads: bool,
    pub writes: bool,
}

/// Waits until one of the files is ready, and says which are. An empty answer means that the time is over.
/// A signal ends the waiting with the error `Interrupted`.
pub fn wait(interests: &[Interest], timeout: Duration) -> Result<Vec<bool>> {
    let mut files: Vec<libc::pollfd> = interests
        .iter()
        .map(|interest| {
            let read = if interest.reads { libc::POLLIN } else { 0 };
            let write = if interest.writes { libc::POLLOUT } else { 0 };
            libc::pollfd { fd: interest.file, events: read | write, revents: 0 }
        })
        .collect();
    let timeout = libc::c_int::try_from(timeout.as_millis()).unwrap_or(libc::c_int::MAX);
    // SAFETY: the list has as many entries as the call is told.
    let count = unsafe { libc::poll(files.as_mut_ptr(), files.len() as libc::nfds_t, timeout) };
    match count {
        0 => Ok(Vec::new()),
        1.. => Ok(files.iter().map(|file| file.revents != 0).collect()),
        _ => Err(Error::last_os_error()),
    }
}
