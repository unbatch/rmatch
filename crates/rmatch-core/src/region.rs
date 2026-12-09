//! Zero-copy memory region abstraction supporting owned vectors, shared `Arc<[u8]>`, and `mmap`-backed slices.
//!
//! `Region<T>` caches a direct aligned `(ptr, len)` view so `as_slice()` and indexing are completely branchless.

#[cfg(target_endian = "big")]
compile_error!("RMATCH01 / RGRAPH01 zero-copy POD serialization requires a little-endian target");

use std::fmt;
use std::mem::ManuallyDrop;
use std::ops::{Deref, Index};
use std::ptr::NonNull;
use std::slice::SliceIndex;
use std::sync::Arc;

#[cfg(feature = "mmap")]
use memmap2::Mmap;

mod private {
    pub trait Sealed {}

    impl Sealed for u8 {}
    impl Sealed for u16 {}
    impl Sealed for u32 {}
    impl Sealed for u64 {}
    impl Sealed for i32 {}
    impl Sealed for i64 {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Sealed marker trait for little-endian plain-old-data primitives stored in binary sections.
///
/// # Safety
/// Every bit pattern must be valid for `Self`, `Self` must have no padding bytes,
/// `Self` must have no `Drop` glue, and `size_of::<Self>() > 0`.
pub unsafe trait Pod: private::Sealed + Copy + Send + Sync + 'static {}

// SAFETY: `u8` is a non-ZST primitive with no padding, no invalid bit patterns, and no drop glue.
unsafe impl Pod for u8 {}
// SAFETY: `u16` is a non-ZST primitive with no padding, no invalid bit patterns, and no drop glue.
unsafe impl Pod for u16 {}
// SAFETY: `u32` is a non-ZST primitive with no padding, no invalid bit patterns, and no drop glue.
unsafe impl Pod for u32 {}
// SAFETY: `u64` is a non-ZST primitive with no padding, no invalid bit patterns, and no drop glue.
unsafe impl Pod for u64 {}
// SAFETY: `i32` is a non-ZST primitive with no padding, no invalid bit patterns, and no drop glue.
unsafe impl Pod for i32 {}
// SAFETY: `i64` is a non-ZST primitive with no padding, no invalid bit patterns, and no drop glue.
unsafe impl Pod for i64 {}
// SAFETY: `f32` is a non-ZST primitive with no padding, no invalid bit patterns, and no drop glue.
unsafe impl Pod for f32 {}
// SAFETY: `f64` is a non-ZST primitive with no padding, no invalid bit patterns, and no drop glue.
unsafe impl Pod for f64 {}

/// View a slice of POD elements as raw little-endian bytes (on little-endian targets).
#[must_use]
#[inline]
pub fn as_bytes<T: Pod>(slice: &[T]) -> &[u8] {
    // SAFETY: `T: Pod` has no padding or uninitialized bytes and `slice` is valid for its full byte length.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

enum RegionBacking {
    /// Owned heap allocation stored as raw capacity so moving `Region` never retags `ptr`.
    Owned {
        cap: usize,
    },
    Shared {
        buf: Arc<[u8]>,
        byte_offset: usize,
    },
    #[cfg(feature = "mmap")]
    Mapped {
        mmap: Arc<Mmap>,
        byte_offset: usize,
    },
}

/// Zero-copy immutable slice backing an owned `Vec<T>`, a shared `Arc<[u8]>` buffer, or an aligned `Mmap` range.
///
/// Stores a direct `(ptr, len)` view alongside the backing owner so hot-path indexing is branchless.
pub struct Region<T: Pod> {
    ptr: NonNull<T>,
    len: usize,
    backing: RegionBacking,
}

impl<T: Pod> Drop for Region<T> {
    fn drop(&mut self) {
        if let RegionBacking::Owned { cap } = self.backing
            && cap > 0
        {
            // SAFETY: `self.ptr`, `self.len`, and `cap` came from `ManuallyDrop<Vec<T>>` in `Region::owned`,
            // `cap > 0` guarantees a live global-allocator buffer for `T`, and `Region::drop` runs once.
            unsafe {
                drop(Vec::from_raw_parts(self.ptr.as_ptr(), self.len, cap));
            }
        }
    }
}

// SAFETY: `T: Pod` is `Send + Sync`, all backing variants (owned heap buffer, `Arc<[u8]>`, `Arc<Mmap>`)
// are safe to transfer across threads, and `Region<T>` exposes only immutable `&[T]` views after construction.
unsafe impl<T: Pod> Send for Region<T> {}
// SAFETY: `T: Pod` is `Send + Sync`, all backing variants are thread-safe for concurrent shared reads,
// and `Region<T>` exposes only immutable `&[T]` views after construction.
unsafe impl<T: Pod> Sync for Region<T> {}

impl<T: Pod> fmt::Debug for Region<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.backing {
            RegionBacking::Owned { .. } => {
                f.debug_struct("Region::Owned").field("len", &self.len).finish_non_exhaustive()
            }
            RegionBacking::Shared { byte_offset, .. } => f
                .debug_struct("Region::Shared")
                .field("byte_offset", byte_offset)
                .field("len", &self.len)
                .finish_non_exhaustive(),
            #[cfg(feature = "mmap")]
            RegionBacking::Mapped { byte_offset, .. } => f
                .debug_struct("Region::Mapped")
                .field("byte_offset", byte_offset)
                .field("len", &self.len)
                .finish_non_exhaustive(),
        }
    }
}

impl<T: Pod> Default for Region<T> {
    fn default() -> Self {
        Self::empty()
    }
}

impl<T: Pod> Clone for Region<T> {
    fn clone(&self) -> Self {
        match &self.backing {
            RegionBacking::Owned { .. } => Self::owned(self.as_slice().to_vec()),
            RegionBacking::Shared { buf, byte_offset } => Self {
                ptr: self.ptr,
                len: self.len,
                backing: RegionBacking::Shared { buf: Arc::clone(buf), byte_offset: *byte_offset },
            },
            #[cfg(feature = "mmap")]
            RegionBacking::Mapped { mmap, byte_offset } => Self {
                ptr: self.ptr,
                len: self.len,
                backing: RegionBacking::Mapped { mmap: Arc::clone(mmap), byte_offset: *byte_offset },
            },
        }
    }
}

impl<T: Pod> Region<T> {
    /// Construct an owned region from a `Vec<T>`.
    #[must_use]
    pub fn owned(v: Vec<T>) -> Self {
        let mut v = ManuallyDrop::new(v);
        let len = v.len();
        let cap = v.capacity();
        // SAFETY: `Vec::as_mut_ptr` is always non-null and aligned for `T` (dangling when `cap == 0`).
        let ptr = unsafe { NonNull::new_unchecked(v.as_mut_ptr()) };
        Self { ptr, len, backing: RegionBacking::Owned { cap } }
    }

    /// Construct an empty region.
    #[must_use]
    pub const fn empty() -> Self {
        Self { ptr: NonNull::dangling(), len: 0, backing: RegionBacking::Owned { cap: 0 } }
    }

    /// Construct a zero-copy region over an `Arc<[u8]>` range if aligned, else fall back to copying into `Owned`.
    #[must_use]
    pub fn from_shared_bytes(buf: Arc<[u8]>, byte_offset: usize, len: usize) -> Option<Self> {
        let byte_len = len.checked_mul(std::mem::size_of::<T>())?;
        let end = byte_offset.checked_add(byte_len)?;
        if end > buf.len() {
            return None;
        }
        if len == 0 {
            return Some(Self::empty());
        }
        // SAFETY: `byte_offset < end <= buf.len()`.
        let raw_ptr = unsafe { buf.as_ptr().add(byte_offset) };
        let typed_ptr = raw_ptr.cast::<T>();
        if typed_ptr.is_aligned() {
            // SAFETY: `typed_ptr` is non-null, aligned to `T`, and valid for `len` elements while `Arc<[u8]>` lives.
            let ptr = unsafe { NonNull::new_unchecked(typed_ptr.cast_mut()) };
            Some(Self { ptr, len, backing: RegionBacking::Shared { buf, byte_offset } })
        } else {
            Self::from_le_bytes(&buf[byte_offset..end])
        }
    }

    /// Construct a zero-copy mapped region over an `Mmap` range.
    ///
    /// Returns `None` if bounds overflow or alignment requirements of `T` are violated.
    #[cfg(feature = "mmap")]
    #[must_use]
    pub fn from_mmap(mmap: Arc<Mmap>, byte_offset: usize, len: usize) -> Option<Self> {
        let byte_len = len.checked_mul(std::mem::size_of::<T>())?;
        let end = byte_offset.checked_add(byte_len)?;
        if end > mmap.len() {
            return None;
        }
        if len == 0 {
            return Some(Self::empty());
        }
        // SAFETY: `byte_offset < end <= mmap.len()`.
        let raw_ptr = unsafe { mmap.as_ptr().add(byte_offset) };
        let typed_ptr = raw_ptr.cast::<T>();
        if !typed_ptr.is_aligned() {
            return None;
        }
        // SAFETY: `typed_ptr` is non-null, aligned to `T`, and valid for `len` elements while `Arc<Mmap>` lives.
        let ptr = unsafe { NonNull::new_unchecked(typed_ptr.cast_mut()) };
        Some(Self { ptr, len, backing: RegionBacking::Mapped { mmap, byte_offset } })
    }

    /// Advise the OS kernel that this mapped region will be accessed randomly (`MADV_RANDOM`).
    /// No-op on non-Unix targets or non-mapped regions.
    pub fn advise_random(&self) {
        #[cfg(all(feature = "mmap", unix))]
        if let RegionBacking::Mapped { mmap, byte_offset } = &self.backing {
            let byte_len = self.len.saturating_mul(std::mem::size_of::<T>());
            if byte_len > 0 {
                let _ = mmap.advise_range(memmap2::Advice::Random, *byte_offset, byte_len);
            }
        }
    }

    /// Advise the OS kernel to prefetch this mapped region (`MADV_WILLNEED`).
    /// No-op on non-Unix targets or non-mapped regions.
    pub fn advise_willneed(&self) {
        #[cfg(all(feature = "mmap", unix))]
        if let RegionBacking::Mapped { mmap, byte_offset } = &self.backing {
            let byte_len = self.len.saturating_mul(std::mem::size_of::<T>());
            if byte_len > 0 {
                let _ = mmap.advise_range(memmap2::Advice::WillNeed, *byte_offset, byte_len);
            }
        }
    }

    /// Touch one byte per 4 KiB OS page in this region to prefault mapped pages into RAM.
    ///
    /// Automatically parallelizes across multi-megabyte regions (`>= 4 MiB`) on native targets
    /// to saturate NVMe/memory bandwidth during snapshot warmup.
    #[must_use]
    pub fn prefault(&self) -> u8 {
        let bytes = as_bytes(self.as_slice());
        if bytes.is_empty() {
            return 0;
        }
        let last_byte = *bytes.last().unwrap_or(&0);

        #[cfg(not(target_family = "wasm"))]
        {
            const PARALLEL_THRESHOLD: usize = 4 * 1024 * 1024;
            const MIN_CHUNK_BYTES: usize = 2 * 1024 * 1024;
            if bytes.len() >= PARALLEL_THRESHOLD {
                let max_threads = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get).min(8);
                let threads = (bytes.len() / MIN_CHUNK_BYTES).clamp(1, max_threads);
                if threads > 1 {
                    // Align chunk stride to 4 KiB OS page boundaries.
                    let raw_chunk = bytes.len().div_ceil(threads);
                    let chunk_bytes = raw_chunk.div_ceil(4096).saturating_mul(4096).max(MIN_CHUNK_BYTES);
                    let acc = std::thread::scope(|s| {
                        let mut handles = Vec::with_capacity(threads);
                        for chunk in bytes.chunks(chunk_bytes) {
                            handles.push(s.spawn(move || prefault_slice(chunk)));
                        }
                        let mut combined = 0u8;
                        for h in handles {
                            combined ^= h.join().unwrap_or(0);
                        }
                        combined
                    });
                    return std::hint::black_box(acc ^ last_byte);
                }
            }
        }

        std::hint::black_box(prefault_slice(bytes) ^ last_byte)
    }

    /// Copy elements from raw little-endian bytes into an owned region.
    #[must_use]
    pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
        let elem = std::mem::size_of::<T>();
        if elem == 0 || !bytes.len().is_multiple_of(elem) {
            return None;
        }
        let len = bytes.len() / elem;
        let mut out: Vec<T> = Vec::with_capacity(len);
        if len > 0 {
            // SAFETY: `bytes` and `out` do not overlap (`out` was freshly allocated), and `out` has
            // capacity for `len` elements (`bytes.len()` bytes).
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr().cast::<u8>(), bytes.len());
            }
            // SAFETY: `T: Pod` allows any bit pattern, target is little-endian, and all `len` elements
            // were initialized by the byte copy above.
            unsafe {
                out.set_len(len);
            }
        }
        Some(Self::owned(out))
    }

    #[must_use]
    #[inline]
    pub const fn as_slice(&self) -> &[T] {
        // SAFETY: `ptr` is non-null, aligned to `T`, and valid for `len` immutable elements owned by `self.backing`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[inline]
fn prefault_slice(bytes: &[u8]) -> u8 {
    let mut acc = 0u8;
    let mut i = 0usize;
    while i < bytes.len() {
        acc ^= bytes[i];
        i += 4096;
    }
    std::hint::black_box(acc)
}

impl<T: Pod> Deref for Region<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Pod, I: SliceIndex<[T]>> Index<I> for Region<T> {
    type Output = I::Output;

    #[inline]
    fn index(&self, index: I) -> &Self::Output {
        &self.as_slice()[index]
    }
}

impl<T: Pod> From<Vec<T>> for Region<T> {
    fn from(v: Vec<T>) -> Self {
        Self::owned(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn branchless_region_clone_and_parallel_prefault_work() {
        // Exercise parallel prefault (>= 4 MiB) + branchless indexing + owned/shared clone stability
        let data: Vec<u32> = (0u32..1_200_000).collect(); // 4.8 MiB
        let reg = Region::owned(data);
        assert_eq!(reg.len(), 1_200_000);
        assert_eq!(reg[0], 0);
        assert_eq!(reg[1_199_999], 1_199_999);
        let raw_bytes = as_bytes(reg.as_slice());
        let expected_xor = prefault_slice(raw_bytes) ^ *raw_bytes.last().unwrap();
        let par_xor = reg.prefault();
        assert_eq!(par_xor, expected_xor);

        // Non-zero chunk boundary bytes must also produce bit-identical serial vs parallel XOR
        let ones = vec![1u8; 4_800_000];
        let ones_reg = Region::owned(ones);
        let ones_bytes = as_bytes(ones_reg.as_slice());
        let expected_ones_xor = prefault_slice(ones_bytes) ^ *ones_bytes.last().unwrap();
        assert_eq!(ones_reg.prefault(), expected_ones_xor);

        // Moving and cloning an Owned Region must preserve valid pointers
        let cloned = reg.clone();
        drop(reg);
        assert_eq!(cloned[123_456], 123_456);

        let shared: Arc<[u8]> = Arc::from(as_bytes(&[10u32, 20, 30, 40]));
        let sreg = Region::<u32>::from_shared_bytes(shared, 0, 4).unwrap();
        assert_eq!(sreg.as_slice(), &[10, 20, 30, 40]);
    }

    #[test]
    fn owned_region_move_drop_empty_with_capacity_and_unaligned_shared() {
        fn take_and_read(r: Region<u32>) -> u32 {
            let val = r[2];
            drop(r);
            val
        }

        // Empty / default regions must be safe to read, clone, and drop
        let empty = Region::<u32>::empty();
        assert!(empty.is_empty());
        assert_eq!(empty.clone().as_slice(), &[] as &[u32]);
        let def: Region<u64> = Region::default();
        assert!(def.is_empty());

        // Empty Vec with non-zero capacity must deallocate cleanly without leaking or UB
        let empty_cap: Region<u64> = Region::owned(Vec::with_capacity(32));
        assert!(empty_cap.is_empty());
        assert_eq!(empty_cap.as_slice(), &[] as &[u64]);
        drop(empty_cap);

        // Moving and cloning an Owned Region by value must keep cached pointers valid under Stacked Borrows
        let r = Region::owned(vec![7u32, 8, 9, 10]);
        let r_clone = r.clone();
        assert_eq!(take_and_read(r), 9);
        assert_eq!(r_clone.as_slice(), &[7, 8, 9, 10]);
        drop(r_clone);

        // Aligned Arc<[u8]> slice (zero-copy Shared variant) + clone + drop original
        let vals: [u64; 2] = [0x1122_3344_5566_7788, 0xAABB_CCDD_EEFF_0011];
        let aligned_shared: Arc<[u8]> = Arc::from(as_bytes(&vals));
        let aligned = Region::<u64>::from_shared_bytes(aligned_shared, 0, 2).unwrap();
        let aligned_clone = aligned.clone();
        drop(aligned);
        assert_eq!(aligned_clone.as_slice(), &vals);

        // Unaligned Arc<[u8]> offset falls back cleanly to owned aligned copy
        let mut raw = vec![0xFFu8];
        raw.extend_from_slice(as_bytes(&vals));
        let shared: Arc<[u8]> = Arc::from(raw);
        let unaligned = Region::<u64>::from_shared_bytes(shared, 1, 2).unwrap();
        assert_eq!(unaligned.as_slice(), &vals);
    }
}
