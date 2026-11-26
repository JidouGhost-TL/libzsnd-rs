// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg_attr(feature = "alloc", doc = include_str!("../README.md"))]
#![cfg_attr(
    not(feature = "alloc"),
    doc = "Standalone pure-Rust PlayStation 1 `ZSNDPSX ` / `ZTRK` audio bank and music sequencer.\n\n\
           Built without the `alloc` feature: exposes zero-copy container views (`ZsndBankView`, \
           `KeymapView`, `ZtrkTrackView`, `ZtrkEventIter`), header/table entry structs, `detect`, \
           `Error`/`Result`, and the 10 hardware SPU reverb presets (`ReverbPreset`, `ReverbParams`). \
           Enable the `alloc` or `std` feature for owned containers (`ZsndBank`, `ZtrkTrack`, `Keymap`) \
           and `ZsndPlayer`."
)]
#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

use core::fmt;

pub mod bank;
#[cfg(feature = "alloc")]
pub mod player;
pub mod reverb;
pub mod sequence;

pub use bank::{
    detect, InstrumentEntry, KeymapEntry, KeymapView, SampleEntry, SectionDesc, TrackEntry,
    WaveformExtent, ZsndBankView, ZsndHeader, HEADER_SIZE, SECTION_COUNT, ZSND_MAGIC,
};
#[cfg(feature = "alloc")]
pub use bank::{Keymap, ZsndBank, ZsndUpload};
#[cfg(feature = "alloc")]
pub use player::{
    compute_pitch, RenderConfig, RenderResult, TrackSnapshot, ZsndPlayer, CENT_LUT, SEMITONE_LUT,
    ZSND_TICK_RATE_HZ,
};
pub use reverb::{ReverbParams, ReverbPreset};
#[cfg(feature = "alloc")]
pub use sequence::ZtrkTrack;
pub use sequence::{ZtrkCommand, ZtrkEvent, ZtrkEventIter, ZtrkTrackView, ZTRK_MAGIC};

/// Crate-wide result type alias for `libzsnd`.
pub type Result<T> = core::result::Result<T, Error>;

/// Errors returned by `libzsnd` parsing, upload, and playback APIs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Error {
    /// Input buffer was shorter than required for a header, table, or operand.
    UnexpectedEof(&'static str),
    /// Input did not begin with the expected `"ZSNDPSX "` or `"ZTRK"` magic.
    InvalidMagic,
    /// Header or directory field violated a structural invariant.
    InvalidHeader(&'static str),
    /// Offset, index, jump target, or SPU RAM address was out of range.
    OutOfRange(&'static str),
    /// An invalid configuration or argument was supplied.
    InvalidArgument(&'static str),
    /// An underlying `libspu2` device error occurred.
    Spu(libspu2::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof(ctx) => write!(f, "unexpected end of data: {ctx}"),
            Self::InvalidMagic => write!(f, "invalid ZSNDPSX/ZTRK magic header"),
            Self::InvalidHeader(msg) => write!(f, "invalid ZSND header: {msg}"),
            Self::OutOfRange(msg) => write!(f, "out of range: {msg}"),
            Self::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            Self::Spu(err) => write!(f, "SPU error: {err}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Spu(err) => Some(err),
            _ => None,
        }
    }
}

impl From<libspu2::Error> for Error {
    fn from(err: libspu2::Error) -> Self {
        Self::Spu(err)
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Error>();
    assert_send_sync::<ZsndHeader>();
    assert_send_sync::<SectionDesc>();
    assert_send_sync::<InstrumentEntry>();
    assert_send_sync::<SampleEntry>();
    assert_send_sync::<WaveformExtent>();
    assert_send_sync::<TrackEntry>();
    assert_send_sync::<KeymapEntry>();
    assert_send_sync::<KeymapView<'static>>();
    assert_send_sync::<ZsndBankView<'static>>();
    assert_send_sync::<ZtrkCommand>();
    assert_send_sync::<ZtrkEvent>();
    assert_send_sync::<ZtrkTrackView<'static>>();
    assert_send_sync::<ReverbPreset>();
    assert_send_sync::<ReverbParams>();
    #[cfg(feature = "alloc")]
    {
        assert_send_sync::<Keymap>();
        assert_send_sync::<ZsndBank>();
        assert_send_sync::<ZsndUpload>();
        assert_send_sync::<ZtrkTrack>();
        assert_send_sync::<RenderConfig>();
        assert_send_sync::<RenderResult>();
        assert_send_sync::<TrackSnapshot>();
        assert_send_sync::<ZsndPlayer>();
    }
};
