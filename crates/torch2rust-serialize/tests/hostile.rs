// SPDX-License-Identifier: BSD-3-Clause

//! Files that somebody made to do harm, and files that were damaged. Loading them must not panic, hang,
//! or reserve much more memory than the file has, and a tensor that is loaded lies in its storage.

mod common;

use common::{bytes_of, describe, kind};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::io::Cursor;
use std::time::{Duration, Instant};
use torch2rust_aten::{Dict, IValue, Tensor};
use torch2rust_c10::{ErrorKind, Result, ScalarType};
use torch2rust_serialize::{safetensors, save_to, try_load_from};

/// Counts the memory of each thread.
struct Counting;

thread_local! {
    static USED: Cell<usize> = const { Cell::new(0) };
    static PEAK: Cell<usize> = const { Cell::new(0) };
}

fn count(added: usize, removed: usize) {
    // Not `with`: memory is also given back while a thread ends.
    let _ = USED.try_with(|used| {
        used.set((used.get() + added).saturating_sub(removed));
        let _ = PEAK.try_with(|peak| peak.set(peak.get().max(used.get())));
    });
}

// SAFETY: every call goes to the allocator of the system with the same arguments.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size(), 0);
        // SAFETY: the caller keeps the contract, which is the same.
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size(), 0);
        // SAFETY: as above.
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, data: *mut u8, layout: Layout) {
        count(0, layout.size());
        // SAFETY: as above.
        unsafe { System.dealloc(data, layout) }
    }
    unsafe fn realloc(&self, data: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // Both blocks exist for a moment.
        count(size, 0);
        count(0, layout.size());
        // SAFETY: as above.
        unsafe { System.realloc(data, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Loads a file under the limits that hold for every file.
fn measured<T>(size: usize, load: impl FnOnce() -> Result<T>) -> Result<T> {
    let before = USED.get();
    PEAK.set(before);
    let start = Instant::now();
    let result = load();
    let (time, memory) = (start.elapsed(), PEAK.get() - before);
    assert!(memory <= 256 * size + (1 << 20), "{memory} bytes of memory for {size} bytes");
    let limit = Duration::from_millis(1000) + Duration::from_micros(20) * size as u32;
    assert!(time < limit, "{time:?} for {size} bytes");
    result
}

fn load(file: &[u8]) -> Result<IValue> {
    let value = measured(file.len(), || try_load_from(Cursor::new(file)))?;
    check(&value);
    Ok(value)
}

fn load_tensors(file: &[u8]) -> Result<Dict> {
    let tensors = measured(file.len(), || safetensors::try_load(file))?;
    tensors.values().for_each(check);
    Ok(tensors)
}

/// Fails if an element of a tensor is outside its storage. This does not use the check of the library.
fn check(value: &IValue) {
    match value {
        IValue::Tensor(tensor) => {
            let storage = tensor.storage();
            assert_eq!(bytes_of(&storage).len(), storage.nbytes());
            let (sizes, strides) = (tensor.sizes(), tensor.strides());
            if sizes.contains(&0) {
                return;
            }
            let last: i128 =
                sizes.iter().zip(&strides).map(|(n, s)| i128::from(*n - 1) * i128::from(*s)).sum();
            let end = (i128::from(tensor.storage_offset()) + last + 1) * tensor.itemsize() as i128;
            assert!(
                sizes.iter().all(|size| *size > 0) && strides.iter().all(|stride| *stride >= 0)
            );
            assert!(tensor.storage_offset() >= 0 && end <= storage.nbytes() as i128);
        }
        IValue::List(items) | IValue::Tuple(items) => items.iter().for_each(check),
        IValue::Dict(dict) => {
            dict.values().for_each(check);
            if let Some(metadata) = dict.metadata() {
                metadata.values().for_each(check);
            }
        }
        _ => {}
    }
}

/// SplitMix64.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, limit: usize) -> usize {
        (self.next() % limit as u64) as usize
    }
}

fn small_value() -> IValue {
    let x = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]);
    let mut state = Dict::from([(0, IValue::from((0.9, 7))), (1, vec![Some("text"), None].into())]);
    state.set_metadata(Some(Dict::from([("", Dict::from([("version", 2)]))])));
    let bytes = IValue::from(Tensor::from_slice(&[1u8, 2, 3], [3]));
    IValue::from(Dict::from([
        ("x", (&x).into()),
        ("again", x.into()),
        ("state", state.into()),
        ("n", bytes),
    ]))
}

fn small_file() -> Vec<u8> {
    let mut file = Vec::new();
    save_to(small_value(), &mut file);
    file
}

fn small_tensors() -> Vec<u8> {
    let x = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], [2, 2]);
    let y = Tensor::from_slice(&[1i64, 2, 3], [3]);
    let metadata = [("format".to_owned(), "pt".to_owned())].into();
    safetensors::save(&Dict::from([("x", x), ("y", y)]), &metadata)
}

/// Builds zip archives with any mistake.
#[derive(Default)]
struct Zip {
    bytes: Vec<u8>,
    directory: Vec<u8>,
    count: u64,
}

struct Entry<'a> {
    name: &'a str,
    header: u32,
    stored_size: u32,
    size: u32,
    method: u16,
    flags: u16,
    extra: Vec<u8>,
}

impl Zip {
    /// A record as it should be. Returns its entry without adding it to the directory.
    fn record<'a>(&mut self, name: &'a str, data: &[u8]) -> Entry<'a> {
        let header = self.bytes.len() as u32;
        self.bytes.extend(b"PK\x03\x04");
        self.bytes.extend([0; 22]);
        self.bytes.extend((name.len() as u16).to_le_bytes());
        self.bytes.extend([0; 2]);
        self.bytes.extend(name.as_bytes());
        self.bytes.extend(data);
        let size = data.len() as u32;
        Entry { name, header, stored_size: size, size, method: 0, flags: 0, extra: Vec::new() }
    }

    fn list(&mut self, entry: Entry) {
        let directory = &mut self.directory;
        directory.extend(b"PK\x01\x02");
        directory.extend([0; 4]);
        directory.extend([entry.flags, entry.method].map(u16::to_le_bytes).as_flattened());
        directory.extend([0; 8]);
        directory.extend([entry.stored_size, entry.size].map(u32::to_le_bytes).as_flattened());
        directory.extend((entry.name.len() as u16).to_le_bytes());
        directory.extend((entry.extra.len() as u16).to_le_bytes());
        directory.extend([0; 10]);
        directory.extend(entry.header.to_le_bytes());
        directory.extend(entry.name.as_bytes());
        directory.extend(entry.extra);
        self.count += 1;
    }

    fn add(&mut self, name: &str, data: &[u8]) {
        let entry = self.record(name, data);
        self.list(entry);
    }

    /// An archive with everything that a file needs, for the given pickle.
    fn with_pickle(pickle: &[u8]) -> Zip {
        let mut zip = Zip::default();
        zip.add("a/data.pkl", pickle);
        zip.add("a/version", b"3\n");
        zip
    }

    fn finish(self) -> Vec<u8> {
        let (start, size, count) =
            (self.bytes.len() as u32, self.directory.len() as u32, self.count);
        self.finish_with(count as u16, size, start)
    }

    fn finish_with(mut self, count: u16, size: u32, start: u32) -> Vec<u8> {
        self.bytes.append(&mut self.directory);
        self.bytes.extend(b"PK\x05\x06\0\0\0\0");
        self.bytes.extend([count, count].map(u16::to_le_bytes).as_flattened());
        self.bytes.extend([size, start].map(u32::to_le_bytes).as_flattened());
        self.bytes.extend([0; 2]);
        self.bytes
    }

    /// With the numbers in the header for large archives.
    fn finish_64(mut self, position: Option<u64>, count: u64, size: u64, start: u64) -> Vec<u8> {
        self.bytes.append(&mut self.directory);
        let end = self.bytes.len() as u64;
        self.bytes.extend(b"PK\x06\x06");
        self.bytes.extend(44u64.to_le_bytes());
        self.bytes.extend([0; 12]);
        self.bytes.extend([count, count, size, start].map(u64::to_le_bytes).as_flattened());
        self.bytes.extend(b"PK\x06\x07\0\0\0\0");
        self.bytes.extend(position.unwrap_or(end).to_le_bytes());
        self.bytes.extend(1u32.to_le_bytes());
        self.finish_with(u16::MAX, u32::MAX, u32::MAX)
    }
}

fn load_pickle(program: &[u8]) -> Result<IValue> {
    let mut pickle = b"\x80\x02".to_vec();
    pickle.extend(program);
    pickle.push(b'.');
    let mut zip = Zip::with_pickle(&pickle);
    zip.add("a/data/0", &[0; 24]);
    load(&zip.finish())
}

#[test]
fn a_file_that_ends_early_is_an_error() {
    let file = small_file();
    let value = describe(&load(&file).unwrap());
    assert_eq!(value, describe(&small_value()));
    for size in 0..file.len() {
        let expected = if size < 4 { ErrorKind::Unpickling } else { ErrorKind::Runtime };
        assert_eq!(kind(load(&file[..size])), expected, "{size} bytes");
    }
    // Longer than what the search for the directory reads at once.
    let mut large = Vec::new();
    save_to(Tensor::from_vec(vec![1.5f32; 50000], [50000]), &mut large);
    load(&large).unwrap();
    let mut random = Random(1);
    for _ in 0..500 {
        let size = random.below(large.len());
        assert!(load(&large[..size]).is_err(), "{size} bytes");
    }

    let file = small_tensors();
    assert_eq!(load_tensors(&file).unwrap().len(), 2);
    for size in 0..file.len() {
        assert_eq!(kind(load_tensors(&file[..size])), ErrorKind::Value, "{size} bytes");
    }
}

/// Every byte once with a few other values, and many changes of several bytes.
#[test]
fn changed_bytes_do_no_harm() {
    torch2rust_autograd::register();
    let mut random = Random(2);
    let (pt, tensors) = (small_file(), small_tensors());
    let mut loaded = 0;
    for (file, is_pt) in [(&pt, true), (&tensors, false)] {
        let mut try_changes = |changes: &[(usize, u8)]| {
            let mut file = file.clone();
            for (place, byte) in changes {
                file[*place] = *byte;
            }
            loaded +=
                usize::from(if is_pt { load(&file).is_ok() } else { load_tensors(&file).is_ok() });
        };
        for (place, old) in file.iter().enumerate() {
            for byte in [0, 0xff, old ^ 1, old ^ 0x80, random.next() as u8] {
                try_changes(&[(place, byte)]);
            }
        }
        for _ in 0..5000 {
            let count = 1 + random.below(4);
            let change = |_| (random.below(file.len()), random.next() as u8);
            try_changes(&(0..count).map(change).collect::<Vec<_>>());
        }
    }
    // Changed numbers in tensors and changed padding are not noticed, as in PyTorch.
    assert!(loaded > 1000);
}

/// Pickles that are almost right, and random programs of the machine.
#[test]
fn random_pickles_do_no_harm() {
    torch2rust_autograd::register();
    let mut random = Random(3);
    let file = small_file();
    let pickle = {
        let start = file.windows(4).position(|bytes| bytes == b"\x80\x02}q").unwrap();
        let end = file.windows(4).position(|bytes| bytes == b"PK\x07\x08").unwrap();
        &file[start..end]
    };
    let run = |pickle: &[u8]| {
        let mut zip = Zip::with_pickle(pickle);
        zip.add("a/data/0", &[0; 24]);
        zip.add("a/data/1", &[0; 3]);
        load(&zip.finish()).is_ok()
    };
    assert!(run(pickle));
    let mut loaded = 0;
    for _ in 0..20000 {
        let mut changed = pickle.to_vec();
        match random.below(4) {
            0 => {
                changed.remove(random.below(pickle.len()));
            }
            1 => changed.insert(random.below(pickle.len()), pickle[random.below(pickle.len())]),
            2 => {
                let (a, b) = (random.below(pickle.len()), random.below(pickle.len()));
                changed.splice(a..a, pickle[a.min(b)..a.max(b)].iter().copied());
            }
            _ => changed[random.below(pickle.len())] = pickle[random.below(pickle.len())],
        }
        loaded += usize::from(run(&changed));
    }
    assert!(loaded > 100, "{loaded}");

    // The parts of which valid programs consist, in any order.
    let text =
        |text: &str| [&b"X"[..], &(text.len() as u32).to_le_bytes(), text.as_bytes()].concat();
    let mut parts: Vec<Vec<u8>> = [
        &b"("[..],
        b"(",
        b"N",
        b"\x88",
        b"\x89",
        b"K\0",
        b"K\x01",
        b"K\x03",
        b"J\xff\xff\xff\xff",
        b"M\0\x01",
        b"\x8a\x08\xff\xff\xff\xff\xff\xff\xff\x7f",
        b"\x8a\x01\x80",
        b"G?\xf0\0\0\0\0\0\0",
        b")",
        b"\x85",
        b"\x86",
        b"\x87",
        b"t",
        b"t",
        b"]",
        b"a",
        b"e",
        b"}",
        b"s",
        b"u",
        b"R",
        b"R",
        b"R",
        b"\x81",
        b"b",
        b"Q",
        b"Q",
        b"h\0",
        b"h\x01",
        b"q\0",
        b"q\x01",
        b"j\x01\0\0\0",
        b"r\xff\xff\xff\xff",
        b"ccollections\nOrderedDict\n",
        b"ccollections\nCounter\n",
        b"ctorch\nSize\n",
        b"ctorch\ndevice\n",
        b"ctorch._utils\n_rebuild_tensor_v2\n",
        b"ctorch._utils\n_rebuild_tensor_v3\n",
        b"ctorch._utils\n_rebuild_parameter\n",
        b"ctorch\nfloat32\n",
        b"ctorch\nFloatStorage\n",
        b"ctorch.storage\nUntypedStorage\n",
    ]
    .map(<[u8]>::to_vec)
    .into();
    parts.extend(["storage", "0", "1", "cpu", "_metadata"].map(text));
    parts.push([&b"ccollections\nOrderedDict\n)R}"[..], &text("_metadata")].concat());
    parts.push([&b"ccollections\nOrderedDict\n)R}"[..], &text("_metadata"), b"}sb"].concat());
    parts.push(b"ccollections\nCounter\n}K\x1eK\x01s\x85R".to_vec());
    let storage = [
        &b"("[..],
        &text("storage"),
        b"ctorch\nFloatStorage\n",
        &text("0"),
        &text("cpu"),
        b"K\x06tQ",
    ];
    parts.push(storage.concat());
    let hooks = b"ccollections\nOrderedDict\n)R";
    let view = [&b"K\0K\x02K\x03\x86K\x03K\x01\x86\x89"[..], hooks, b"tR"].concat();
    parts.push([&b"ctorch._utils\n_rebuild_tensor_v2\n("[..], &storage.concat(), &view].concat());
    let mut loaded = 0;
    for _ in 0..40000 {
        let length = 1 + random.below(12);
        let mut pickle: Vec<u8> =
            (0..length).flat_map(|_| parts[random.below(parts.len())].clone()).collect();
        pickle.push(b'.');
        loaded += usize::from(run(&pickle));
    }
    assert!(loaded > 1000, "{loaded}");
}

#[test]
fn an_archive_with_wrong_numbers_is_an_error() {
    let pickle = b"\x80\x02K\x01.";
    let good = || Zip::with_pickle(pickle);
    assert_eq!(load(&good().finish()).unwrap().to_int(), 1);
    let (count, size, start) = {
        let zip = good();
        (zip.count, zip.directory.len() as u64, zip.bytes.len() as u64)
    };
    assert_eq!(load(&good().finish_64(None, count, size, start)).unwrap().to_int(), 1);

    let mut files: Vec<(&str, Vec<u8>)> = Vec::new();
    let (size_32, start_32) = (size as u32, start as u32);
    for (count, size, start) in [
        (0, size_32, start_32),
        (3, size_32, start_32),
        (2, size_32 + 1, start_32),
        (2, size_32 - 1, start_32),
        (2, size_32, start_32 + 1),
        (2, size_32, start_32 - 1),
        (2, u32::MAX, start_32),
        (2, size_32, u32::MAX),
        (u16::MAX, u32::MAX, u32::MAX),
    ] {
        files.push(("the end of the directory", good().finish_with(count, size, start)));
    }
    for (position, count, size, start) in [
        (Some(u64::MAX), count, size, start),
        (Some(u64::MAX - 55), count, size, start),
        (Some(0), count, size, start),
        (None, u64::MAX, size, start),
        (None, 1 << 40, size, start),
        (None, count, u64::MAX, start),
        (None, count, size, u64::MAX),
        (None, count, u64::MAX - start + 1, start),
        (None, count, 1 << 62, 1 << 62),
    ] {
        files.push(("the end for large archives", good().finish_64(position, count, size, start)));
    }

    // One more record, whose entry is wrong.
    let data = [7u8; 24];
    let mut wrong = |what, change: &dyn Fn(&mut Entry)| {
        let mut zip = good();
        let mut entry = zip.record("a/data/0", &data);
        change(&mut entry);
        zip.list(entry);
        files.push((what, zip.finish()));
    };
    wrong("a record outside the file", &|entry| entry.header = 1 << 30);
    wrong("a record at the last place", &|entry| entry.header = u32::MAX - 1);
    wrong("a record that is too large", &|entry| (entry.size, entry.stored_size) = (25, 25));
    wrong("a record of 4 GB", &|entry| (entry.size, entry.stored_size) = (1 << 31, 1 << 31));
    wrong("a record with two sizes", &|entry| entry.size = 1 << 30);
    wrong("an encrypted record", &|entry| entry.flags = 1);
    wrong("the place of another record", &|entry| entry.header = 0);
    wrong("the name of another record", &|entry| entry.name = "a/version");
    wrong("a record in another folder", &|entry| entry.name = "b/data/0");
    wrong("a record without a folder", &|entry| entry.name = "data");
    wrong("a large number that is missing", &|entry| entry.size = u32::MAX);
    let large = |numbers: &[u64]| {
        let mut extra = vec![1, 0, 8 * numbers.len() as u8, 0];
        extra.extend(numbers.iter().flat_map(|number| number.to_le_bytes()));
        extra
    };
    wrong("sizes beyond 64 bits in total", &|entry| {
        (entry.size, entry.stored_size) = (u32::MAX, u32::MAX);
        entry.extra = large(&[u64::MAX - 30, u64::MAX - 30]);
    });
    wrong("a place beyond 64 bits in total", &|entry| {
        entry.header = u32::MAX;
        entry.extra = large(&[u64::MAX - 10]);
    });
    wrong("an extra field that is too long", &|entry| {
        entry.header = u32::MAX;
        entry.extra = vec![1, 0, 200, 0, 1];
    });
    for (what, file) in files {
        assert_eq!(kind(load(&file)), ErrorKind::Runtime, "{what}");
    }
}

/// Mistakes in a record that show only when it is read.
#[test]
fn a_record_that_is_not_as_announced_is_an_error() {
    let storage = b"(X\x07\0\0\0storagectorch\nFloatStorage\nX\x01\0\0\x000X\x03\0\0\0cpuK\x06tQ";
    let rest = b"K\0K\x06\x85K\x01\x85\x89ccollections\nOrderedDict\n)RtR.";
    let pickle = [&b"\x80\x02ctorch._utils\n_rebuild_tensor_v2\n("[..], storage, rest].concat();
    let file = |change: &dyn Fn(&mut Zip, &mut Entry)| {
        let mut zip = Zip::with_pickle(&pickle);
        let mut entry = zip.record("a/data/0", &[7; 24]);
        change(&mut zip, &mut entry);
        zip.list(entry);
        load(&zip.finish())
    };
    file(&|_, _| {}).unwrap();
    let refused = |change: &dyn Fn(&mut Zip, &mut Entry), word| {
        let error = file(change).unwrap_err();
        assert!(error.message().contains(word), "{error}");
        assert_eq!(error.kind(), ErrorKind::Runtime);
    };
    refused(&|_, entry| entry.method = 8, "is compressed");
    refused(&|zip, entry| zip.bytes[entry.header as usize] = 0, "no header");
    refused(&|zip, entry| zip.bytes[entry.header as usize + 28] = 1, "reaches into the next one");
    refused(
        &|zip, entry| zip.bytes[entry.header as usize + 27] = 0xff,
        "reaches into the next one",
    );

    // Records that use the same bytes would make the result much larger than the file.
    let mut zip = Zip::with_pickle(&pickle);
    let names: Vec<String> = (0..1000).map(|i| format!("a/data/{i}")).collect();
    let header = zip.record("a/data/0", &[7; 10000]).header;
    for name in &names {
        let (stored_size, size) = (9000, 9000);
        zip.list(Entry { name, header, stored_size, size, method: 0, flags: 0, extra: Vec::new() });
    }
    assert!(load(&zip.finish()).unwrap_err().message().contains("overlaps"));
}

#[test]
fn a_pickle_cannot_make_the_machine_work_or_grow_without_end() {
    let failed = |program: &[u8]| {
        let error = load_pickle(program).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unpickling, "{error}");
        error.message().to_owned()
    };
    const MANY: usize = 200_000;
    // Nesting: as deep as allowed, one more, and very deep in each kind of value.
    let nested = |depth: usize| [b"]".repeat(depth), b"a".repeat(depth - 1)].concat();
    load_pickle(&nested(129)).unwrap();
    assert!(failed(&nested(130)).contains("levels deep"));
    assert!(failed(&nested(MANY)).contains("levels deep"));
    assert!(failed(&[&b")"[..], &b"\x85".repeat(MANY)].concat()).contains("levels deep"));
    assert!(
        failed(&[b"}K\0".repeat(MANY), b"N".to_vec(), b"s".repeat(MANY)].concat())
            .contains("levels deep")
    );
    failed(&b"(".repeat(MANY));

    // Values that contain themselves.
    failed(b"]q\0h\0a");
    failed(b"}q\0K\x01h\0s");
    failed(b"]q\0h\0\x85a");
    // Each level contains the one before several times.
    for (first, level) in [
        (&b"]"[..], &b"q\0](h\0h\0h\0h\0e"[..]),
        (b")", b"q\0h\0h\0\x87"),
        (b"}", b"q\0}(K\0h\0K\x01h\0u"),
    ] {
        assert!(failed(&[first, &level.repeat(100)].concat()).contains("too many places"));
    }
    // One long list that is used many times.
    let long = [&b"](("[..], &b"N".repeat(20000), b"tq\0", &b"h\0".repeat(20000), b"e"].concat();
    assert!(failed(&long).contains("too many places"));
    let keys = (0..2000u16).flat_map(|i| [&b"M"[..], &i.to_le_bytes(), b"N"].concat());
    let keys: Vec<u8> = keys.collect();
    let long = [&b"](}("[..], &keys, b"uq\0", &b"h\0".repeat(2000), b"e"].concat();
    assert!(failed(&long).contains("too many places"));
    // Lists that share something small, as programs do, are fine.
    let shared = [&b"](K\x01K\x02\x86q\0"[..], &b"h\0".repeat(10000), b"e"].concat();
    assert_eq!(load_pickle(&shared).unwrap().to_list().len(), 10001);

    // Tuples that take over a stack which was high before.
    let high = [b"(".repeat(1000), b"N".repeat(MANY), b"t".repeat(1000)].concat();
    assert!(failed(&high).contains("levels deep"));

    // The same with metadata, which counts like the entries.
    let ordered = b"ccollections\nOrderedDict\nq\0)Rq\x01";
    let metadata = b"X\x09\0\0\0_metadataq\x02";
    let state = [&b"}"[..], metadata].concat();
    assert!(failed(&[ordered, &state[..], b"h\x01sb"].concat()).contains("levels deep"));
    let level = b"q\x03h\0)R}h\x02h\x03sb";
    let nested = |depth: usize| [&ordered[..], &state, b"}sb", &level.repeat(depth)].concat();
    load_pickle(&nested(127)).unwrap();
    assert!(failed(&nested(128)).contains("levels deep"));
    assert!(failed(&nested(MANY / 10)).contains("levels deep"));
    let level = b"q\x03h\0)R(K\0h\x03K\x01h\x03u}h\x02h\x03sb";
    let shared = [&ordered[..], &state, b"}sb", &level.repeat(100)].concat();
    assert!(failed(&shared).contains("too many places"));
    // One large metadata for many dictionaries.
    let large = [&b"}("[..], &keys, b"uq\x03"].concat();
    let many =
        [b"](", &ordered[..], &state, &large, b"sq\x04b", &b"h\0)Rh\x04b".repeat(2000), b"e"];
    assert!(failed(&many.concat()).contains("too many places"));
    // One state with many attributes that is set again and again.
    let keys = (0..MANY as u32 / 4).flat_map(|i| [&b"J"[..], &i.to_le_bytes(), b"N"].concat());
    let state = [&b"}("[..], &keys.collect::<Vec<u8>>(), b"uq\x04b"].concat();
    load_pickle(&[&ordered[..], &state, &b"h\x04b".repeat(MANY)].concat()).unwrap();

    // Many small things.
    assert_eq!(
        load_pickle(&[&b"]("[..], &b"N".repeat(MANY), b"e"].concat()).unwrap().to_list().len(),
        MANY
    );
    load_pickle(&[&b"]("[..], &b"}".repeat(MANY), b"e"].concat()).unwrap();
    load_pickle(&[&b"]("[..], &b"]".repeat(MANY), b"e"].concat()).unwrap();
    let memorized =
        (0..MANY as u32).flat_map(|i| [&b"r"[..], &(u32::MAX - i).to_le_bytes()].concat());
    load_pickle(&[b"N".to_vec(), memorized.collect()].concat()).unwrap();
    let keys = (0..MANY as u32 / 4).flat_map(|i| [&b"J"[..], &i.to_le_bytes(), b"N"].concat());
    let dict = load_pickle(&[b"}(".to_vec(), keys.collect(), b"u".to_vec()].concat()).unwrap();
    assert_eq!(dict.to_dict().len(), MANY / 4);

    // A long text that is used many times takes its memory once.
    let text = [&b"](X\x10\x27\0\0"[..], &b"x".repeat(10000), b"q\0", &b"h\0".repeat(20000), b"e"]
        .concat();
    assert_eq!(load_pickle(&text).unwrap().to_list().len(), 20001);
    // The message about a name is short, and it shows control characters as text.
    let name = [&b"c\x1b[31m"[..], &b"x".repeat(MANY), b"\ny\n"].concat();
    let message = failed(&name);
    assert!(message.len() < 1000 && !message.contains('\x1b'), "{message}");

    // Tensors: many of the same storage, and many sizes for one tensor.
    let start = b"ccollections\nOrderedDict\nq\x01)Rctorch._utils\n_rebuild_tensor_v2\nq\0(";
    let storage = b"(X\x07\0\0\0storagectorch\nFloatStorage\nX\x01\0\0\x000X\x03\0\0\0cpuK\x06tQ";
    let view = b"K\0K\x06\x85K\x01\x85\x89h\x01)Rtq\x02R";
    let tensors = [&b"]("[..], start, storage, view, &b"h\0h\x02R".repeat(10000), b"e"].concat();
    assert_eq!(load_pickle(&tensors).unwrap().to_list().len(), 10002);
    let sizes = [&b"("[..], &b"K\x01".repeat(MANY), b"t"].concat();
    let long = [start, &storage[..], b"K\0", &sizes, &sizes, b"\x89h\x01)RtR"].concat();
    assert!(failed(&long).contains("too many for a tensor"));
}

#[test]
fn a_safetensors_header_cannot_name_too_much() {
    let file = |header: &str, data: &[u8]| {
        [&(header.len() as u64).to_le_bytes(), header.as_bytes(), data].concat()
    };
    let twice = r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"a":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#;
    assert_eq!(kind(load_tensors(&file(twice, b"ab"))), ErrorKind::Value);
    let ones = vec!["1"; 100_000].join(",");
    let header = format!(r#"{{"a":{{"dtype":"U8","shape":[{ones}],"data_offsets":[0,1]}}}}"#);
    assert_eq!(kind(load_tensors(&file(&header, b"a"))), ErrorKind::Value);
    for shape in ["[0,9223372036854775808]", "[0,4611686018427387904,4]", "[4611686018427387904,0]"]
    {
        let header = format!(r#"{{"a":{{"dtype":"F64","shape":{shape},"data_offsets":[0,0]}}}}"#);
        let result = load_tensors(&file(&header, b""));
        assert!(result.is_ok() || kind(result) == ErrorKind::Value, "{shape}");
    }
    let complex = r#"{"a":{"dtype":"C64","shape":[1],"data_offsets":[0,8]}}"#;
    assert_eq!(
        load_tensors(&file(complex, &[0; 8])).unwrap()["a"].to_tensor().dtype(),
        ScalarType::ComplexFloat
    );
    assert_eq!(kind(load_tensors(&file(complex, &[0; 7]))), ErrorKind::Value);
    let other = r#"{"a":{"dtype":"F8_E5M2","shape":[1],"data_offsets":[0,1]}}"#;
    assert_eq!(kind(load_tensors(&file(other, &[0]))), ErrorKind::NotImplemented);
    let many: Vec<String> = (0..20000)
        .map(|i| format!(r#""{i}":{{"dtype":"BOOL","shape":[0],"data_offsets":[0,0]}}"#))
        .collect();
    let tensors = load_tensors(&file(&format!("{{{}}}", many.join(",")), b"")).unwrap();
    assert_eq!((tensors.len(), tensors["7"].to_tensor().dtype()), (20000, ScalarType::Bool));
}

#[test]
fn counter_and_source_accept_independent_writes() {
    // PyTorch 2.12.1 returns (Counter({1: 3}), {1: 2, 4: 5}) after both SETITEMs.
    let pair =
        load_pickle(b"}q\0K\x01K\x02sccollections\nCounter\nh\0\x85RK\x01K\x03sh\0K\x04K\x05s\x86")
            .unwrap();
    let counter = pair.to_tuple()[0].to_dict();
    let source = pair.to_tuple()[1].to_dict();
    assert!(counter.is_counter());
    assert_eq!(counter.len(), 1);
    assert_eq!(counter[1i64].to_int(), 3);
    assert!(!source.is_counter());
    assert_eq!(source[1i64].to_int(), 2);
    assert_eq!(source[4i64].to_int(), 5);
}

#[test]
fn counter_rejects_damaged_and_non_numeric_pickles() {
    // Valid Counter({30: 1, 80: 2})
    let valid = b"ccollections\nCounter\n}(K\x1eK\x01KPK\x02u\x85R";
    let loaded = load_pickle(valid).unwrap();
    assert!(loaded.to_dict().is_counter());
    assert_eq!(loaded.to_dict()[30i64].to_int(), 1);
    assert_eq!(loaded.to_dict()[80i64].to_int(), 2);

    // Every truncation of a saved .pt file containing a Counter fails cleanly without panicking.
    let mut counter_file = Vec::new();
    torch2rust_serialize::save_to(&loaded, &mut counter_file);
    for len in 0..counter_file.len() {
        assert!(torch2rust_serialize::try_load_from(Cursor::new(&counter_file[..len])).is_err());
    }

    // Non-numeric value in Counter is rejected.
    let non_numeric = b"ccollections\nCounter\n}K\x01X\x03\0\0\0abcs\x85R";
    assert_eq!(kind(load_pickle(non_numeric)), ErrorKind::Unpickling);

    // Wrong argument types/counts to Counter are rejected.
    let bad_arg = b"ccollections\nCounter\nK\x01\x85R";
    assert_eq!(kind(load_pickle(bad_arg)), ErrorKind::Unpickling);
    let two_args = b"ccollections\nCounter\n}}\x86R";
    assert_eq!(kind(load_pickle(two_args)), ErrorKind::Unpickling);

    // Repeated Counter(d) over a memoized dict cannot blow past the memory limit.
    let mut entries = b"}(K\x01K\x01".to_vec();
    for i in 2u8..=200 {
        entries.extend([b'K', i, b'K', 1]);
    }
    entries.extend(b"uq\0");
    let bomb = [
        &b"ccollections\nCounter\nq\x01"[..],
        &entries,
        b"K\x00](".as_slice(),
        &b"h\x01h\0\x85R".repeat(500),
        b"e",
    ]
    .concat();
    assert_eq!(kind(load_pickle(&bomb)), ErrorKind::Unpickling);
    // STOP returns only None. The machine must bound copies even before converting to IValue.
    let mut discarded = bomb;
    discarded.push(b'N');
    assert_eq!(kind(load_pickle(&discarded)), ErrorKind::Unpickling);
}
