// SPDX-License-Identifier: BSD-3-Clause

//! The kinds of errors and the macros that raise them.

use torch2rust_c10::{
    Error, ErrorKind, Result, torch_check, torch_check_index, torch_check_not_implemented,
    torch_check_type, torch_check_value, torch_check_with, torch_error, torch_internal_assert,
};

/// The table of the specification (R23). It is repeated here because the numbers are part of the
/// C interface and must not change.
const TABLE: [(ErrorKind, i32, &str); 14] = [
    (ErrorKind::Runtime, 1, "RuntimeError"),
    (ErrorKind::Index, 2, "IndexError"),
    (ErrorKind::Value, 3, "ValueError"),
    (ErrorKind::Type, 4, "TypeError"),
    (ErrorKind::NotImplemented, 5, "NotImplementedError"),
    (ErrorKind::OutOfMemory, 6, "torch2rust.OutOfMemoryError"),
    (ErrorKind::Assertion, 7, "AssertionError"),
    (ErrorKind::Key, 8, "KeyError"),
    (ErrorKind::Attribute, 9, "AttributeError"),
    (ErrorKind::Io, 10, "OSError"),
    (ErrorKind::Unpickling, 11, "pickle.UnpicklingError"),
    (ErrorKind::Internal, 12, "RuntimeError"),
    (ErrorKind::Accelerator, 13, "AcceleratorError"),
    (ErrorKind::LinAlg, 14, "torch2rust.linalg.LinAlgError"),
];

#[test]
fn kinds_have_the_numbers_and_names_of_the_specification() {
    assert_eq!(ErrorKind::ALL.len(), TABLE.len());
    for (kind, (expected, code, python)) in ErrorKind::ALL.iter().zip(TABLE) {
        assert_eq!((*kind, kind.code(), kind.python_name()), (expected, code, python));
        assert_eq!(ErrorKind::from_code(code), Some(expected));
        assert_eq!(kind.name(), format!("{expected:?}"));
    }
    assert_eq!(ErrorKind::from_code(0), None, "0 is success");
    assert_eq!(ErrorKind::from_code(15), None);
}

#[test]
fn macros_return_an_error_of_their_kind() {
    fn run(which: u8, holds: bool) -> Result<u8> {
        match which {
            0 => torch_check!(holds, "value {} of {which}", 7),
            1 => torch_check_index!(holds, "index"),
            2 => torch_check_value!(holds, "value"),
            3 => torch_check_type!(holds, "type"),
            4 => torch_check_not_implemented!(holds, "not implemented"),
            5 => torch_check_with!(Key, holds, "key"),
            6 => torch_internal_assert!(holds, "assert {which}"),
            7 => torch_check!(holds),
            _ => torch_internal_assert!(holds),
        }
        Ok(which)
    }
    use ErrorKind::*;
    for (which, kind) in
        [Runtime, Index, Value, Type, NotImplemented, Key, Runtime, Runtime, Runtime]
            .into_iter()
            .enumerate()
    {
        let which = which as u8;
        assert_eq!(run(which, true).unwrap(), which);
        assert_eq!(run(which, false).unwrap_err().kind(), kind, "macro {which}");
    }
    assert_eq!(run(0, false).unwrap_err().message(), "value 7 of 0");
    let message = run(6, false).unwrap_err().to_string();
    assert!(message.contains("holds INTERNAL ASSERT FAILED at"), "{message}");
    assert!(message.contains("assert 6"), "{message}");
    assert!(run(7, false).unwrap_err().message().contains("Expected holds to be true"));
}

#[test]
fn errors_are_small_and_describe_themselves() {
    let error = torch_error!(Value, "bad {}", 1);
    assert_eq!((error.kind(), error.message()), (ErrorKind::Value, "bad 1"));
    assert_eq!(error.to_string(), "bad 1");
    assert_eq!(size_of::<Result<()>>(), size_of::<usize>());
    fn check<T: std::error::Error + Send + Sync + 'static>() {}
    check::<Error>();
}

#[test]
fn a_missing_file_can_be_told_from_other_io_errors() {
    use std::io::ErrorKind::{NotFound, PermissionDenied};
    let missing = Error::from(std::io::Error::new(NotFound, "no such file"));
    assert_eq!((missing.kind(), missing.is_not_found()), (ErrorKind::Io, true));
    let reworded = missing.with_message("no data");
    assert_eq!((reworded.message(), reworded.kind()), ("no data", ErrorKind::Io));
    assert!(reworded.is_not_found(), "another message does not change what went wrong");
    let denied = Error::from(std::io::Error::new(PermissionDenied, "denied"));
    assert_eq!((denied.kind(), denied.is_not_found()), (ErrorKind::Io, false));
}
