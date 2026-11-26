// SPDX-License-Identifier: MIT OR Apache-2.0

//! `ZSNDPSX ` 7-section audio bank parser and SPU RAM uploader.
//!
//! ## Binary Layout (Little-Endian)
//!
//! | Offset | Size | Field |
//! | :--- | :--- | :--- |
//! | `0x00` | `8` | ASCII magic `"ZSNDPSX "` |
//! | `0x08` | `4` | `file_size: u32` (must equal input byte length) |
//! | `0x0C` | `4` | `directory_size: u32` (main-RAM metadata prefix size) |
//! | `0x10` | `56` | 7 section descriptors `(count: u32, offset: u32)` |
//!
//! Section roles:
//! - **Section 0** (`20` B stride): Instrument / patch definitions (sample index, 4.12 pitch scale, volume, signed pan, ADSR, reverb-disable flag).
//! - **Section 1** (`12` B stride): Sample descriptors (waveform index, base SPU pitch).
//! - **Section 2** (`8` B stride): Waveform / SPU-ADPCM extents `(offset: u32, size: u32)`.
//! - **Section 3** (`4` B pointer table): Optional phrase / announcement pointer table.
//! - **Section 4** (`16` B stride): Track table (initial volume, signed pan, instrument index, keymap index, `ZTRK` chunk offset).
//! - **Section 5**: Reserved / opaque section.
//! - **Section 6** (`4` B pointer table): Keymap / drum-map pointer table (`base_note: u8`, `note_count: u8`, `u16`, followed by `note_count` × `(inst_index: u8, transpose_semitones: i8)` pairs).

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(feature = "alloc")]
use libspu2::{Device, PS1_RAM_SIZE};

use crate::sequence::{ZtrkTrackView, ZTRK_MAGIC};
#[cfg(feature = "alloc")]
use crate::sequence::ZtrkTrack;
use crate::{Error, Result};

/// 8-byte ASCII magic at the start of every `ZSNDPSX ` audio bank.
pub const ZSND_MAGIC: [u8; 8] = *b"ZSNDPSX ";

/// Fixed header + 7-section descriptor table size in bytes (`0x48`).
pub const HEADER_SIZE: usize = 72;

/// Number of section descriptors in the `ZSNDPSX ` header.
pub const SECTION_COUNT: usize = 7;

/// Byte stride of a Section 0 instrument record.
pub const INSTRUMENT_STRIDE: usize = 20;

/// Byte stride of a Section 1 sample record.
pub const SAMPLE_STRIDE: usize = 12;

/// Byte stride of a Section 2 waveform extent record.
pub const WAVEFORM_STRIDE: usize = 8;

/// Byte stride of a Section 4 track record.
pub const TRACK_STRIDE: usize = 16;

/// Default PS1 SPU RAM upload base address (leaves `0x0000..0x1010` for hardware capture/dummy buffers).
#[cfg(feature = "alloc")]
pub const SPU_RAM_UPLOAD_BASE: u32 = 0x1010;

/// A `(count, offset)` section descriptor from the `ZSNDPSX ` header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SectionDesc {
    /// Number of entries declared for this section.
    pub count: u32,
    /// Byte offset of this section from the start of the bank.
    pub offset: u32,
}

/// Parsed 72-byte `ZSNDPSX ` header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ZsndHeader {
    /// Declared total file size in bytes (`+0x08`).
    pub file_size: u32,
    /// Size of the main-RAM resident metadata prefix in bytes (`+0x0C`).
    pub directory_size: u32,
    /// The 7 section descriptors (`+0x10..+0x48`).
    pub sections: [SectionDesc; SECTION_COUNT],
}

/// Parsed 20-byte Section 0 instrument / patch record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InstrumentEntry {
    /// Index into Section 1 (sample descriptors).
    pub sample_index: u16,
    /// 4.12 fixed-point pitch multiplier (`0x1000` = `1.0x`).
    pub pitch_scale: u16,
    /// Base instrument volume (`0..=127`).
    pub volume: u8,
    /// Signed base instrument pan (`-127..=+127`, `0` = center).
    pub pan: i8,
    /// PS1 SPU Attack Rate (`0..=127`).
    pub attack_rate: u8,
    /// PS1 SPU Decay Rate (`0..=15`).
    pub decay_rate: u8,
    /// PS1 SPU Sustain Rate (`0..=127`).
    pub sustain_rate: u8,
    /// PS1 SPU Release Rate (`0..=31`).
    pub release_rate: u8,
    /// PS1 SPU Sustain Level (`0..=15`).
    pub sustain_level: u8,
    /// Raw reverb-disable flag byte at `+0x11` (bit 0: `0` = reverb enabled, `1` = disabled).
    pub reverb_flags: u8,
}

impl InstrumentEntry {
    /// Returns `true` if SPU hardware reverb send is enabled for this instrument.
    #[inline]
    #[must_use]
    pub const fn reverb_enabled(&self) -> bool {
        (self.reverb_flags & 1) == 0
    }

    /// Encodes the PS1 SPU `VP_ADSR1` register word (linear attack curve).
    #[inline]
    #[must_use]
    pub const fn adsr1(&self) -> u16 {
        ((self.sustain_level & 0x0F) as u16)
            | (((self.decay_rate & 0x0F) as u16) << 4)
            | (((self.attack_rate & 0x7F) as u16) << 8)
    }

    /// Encodes the PS1 SPU `VP_ADSR2` register word (linear decreasing sustain and release).
    #[inline]
    #[must_use]
    pub const fn adsr2(&self) -> u16 {
        ((self.release_rate & 0x1F) as u16) | (((self.sustain_rate & 0x7F) as u16) << 6) | 0x4000
    }
}

/// Parsed 12-byte Section 1 sample descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SampleEntry {
    /// Index into Section 2 (waveform extents).
    pub waveform_index: u16,
    /// Base PS1 SPU pitch register value (`0x1000` = 44,100 Hz).
    pub base_pitch: u16,
    /// Sample flags / loop indicator at `+0x04`.
    pub flags: u16,
}

/// Parsed 8-byte Section 2 waveform extent pointing to raw SPU-ADPCM data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WaveformExtent {
    /// Byte offset into the bank file.
    pub offset: u32,
    /// Byte length of the SPU-ADPCM waveform.
    pub size: u32,
}

/// Parsed 16-byte Section 4 sequence track descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TrackEntry {
    /// Initial track volume (`0..=127`).
    pub volume: u8,
    /// Initial signed track pan (`-127..=+127`, `0` = center).
    pub pan: i8,
    /// Initial Section 0 instrument index (`0xFF` = none / keymap only).
    pub instrument_index: u8,
    /// Initial Section 6 keymap index (`0xFF` = none).
    pub keymap_index: u8,
    /// Byte offset of this track's `"ZTRK"` chunk in the bank file.
    pub ztrk_offset: u32,
}

/// Single note-mapping entry inside a Section 6 keymap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KeymapEntry {
    /// Section 0 instrument index (`0xFF` = unmapped / silent).
    pub instrument_index: u8,
    /// Signed transpose in semitones (applied as `transpose * 100` cents).
    pub transpose_semitones: i8,
}

/// Zero-copy view of a Section 6 keymap / drum-map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeymapView<'a> {
    /// Lowest MIDI note covered by this keymap.
    pub base_note: u8,
    /// Number of consecutive notes covered (`base_note..base_note + note_count`).
    pub note_count: u8,
    raw_entries: &'a [u8],
}

impl<'a> KeymapView<'a> {
    /// Looks up `note` in this keymap, returning `Some((instrument_index, cents))` if mapped.
    #[inline]
    #[must_use]
    pub fn lookup(&self, note: u8) -> Option<(u8, i16)> {
        if note < self.base_note {
            return None;
        }
        let rel = usize::from(note - self.base_note);
        if rel >= usize::from(self.note_count) {
            return None;
        }
        let off = rel * 2;
        let inst = *self.raw_entries.get(off)?;
        if inst == 0xFF {
            return None;
        }
        let transpose = *self.raw_entries.get(off + 1)? as i8;
        Some((inst, i16::from(transpose) * 100))
    }

    /// Returns the `index`-th [`KeymapEntry`] relative to `base_note`.
    #[inline]
    #[must_use]
    pub fn entry(&self, index: usize) -> Option<KeymapEntry> {
        if index >= usize::from(self.note_count) {
            return None;
        }
        let off = index * 2;
        Some(KeymapEntry {
            instrument_index: *self.raw_entries.get(off)?,
            transpose_semitones: *self.raw_entries.get(off + 1)? as i8,
        })
    }

    /// Materializes an owned [`Keymap`].
    #[cfg(feature = "alloc")]
    #[must_use]
    pub fn to_owned_keymap(&self) -> Keymap {
        let mut entries = Vec::with_capacity(usize::from(self.note_count));
        for i in 0..usize::from(self.note_count) {
            if let Some(entry) = self.entry(i) {
                entries.push(entry);
            }
        }
        Keymap {
            base_note: self.base_note,
            entries,
        }
    }
}

/// Owned Section 6 keymap / drum-map.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Keymap {
    /// Lowest MIDI note covered by this keymap.
    pub base_note: u8,
    /// Per-note mappings starting at `base_note`.
    pub entries: Vec<KeymapEntry>,
}

#[cfg(feature = "alloc")]
impl Keymap {
    /// Looks up `note` in this keymap, returning `Some((instrument_index, cents))` if mapped.
    #[inline]
    #[must_use]
    pub fn lookup(&self, note: u8) -> Option<(u8, i16)> {
        if note < self.base_note {
            return None;
        }
        let rel = usize::from(note - self.base_note);
        let entry = *self.entries.get(rel)?;
        if entry.instrument_index == 0xFF {
            return None;
        }
        Some((entry.instrument_index, i16::from(entry.transpose_semitones) * 100))
    }
}

#[inline]
fn read_u32_le(data: &[u8], off: usize, ctx: &'static str) -> Result<u32> {
    let end = off.checked_add(4).ok_or(Error::OutOfRange(ctx))?;
    let s = data.get(off..end).ok_or(Error::UnexpectedEof(ctx))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Fast, panic-free structural format detector for `ZSNDPSX ` banks.
///
/// Returns `true` if and only if [`ZsndBankView::parse`] succeeds.
#[must_use]
pub fn detect(data: &[u8]) -> bool {
    ZsndBankView::parse(data).is_ok()
}

/// Zero-copy validated view of a `ZSNDPSX ` audio bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZsndBankView<'a> {
    data: &'a [u8],
    header: ZsndHeader,
}

impl<'a> ZsndBankView<'a> {
    /// Validates and parses a `ZSNDPSX ` audio bank without copying payload data.
    ///
    /// Accepts empty 72-byte banks (0 instruments, 0 tracks), waveform-only banks,
    /// SFX-only banks, and full multi-track sequenced banks with keymaps.
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        let total_len = data.len();
        if total_len < HEADER_SIZE {
            return Err(Error::UnexpectedEof("ZSNDPSX header"));
        }
        if data[..8] != ZSND_MAGIC {
            return Err(Error::InvalidMagic);
        }

        let file_size = read_u32_le(data, 8, "file_size")?;
        if u64::from(file_size) != total_len as u64 {
            return Err(Error::InvalidHeader("declared file_size does not match input length"));
        }

        let directory_size = read_u32_le(data, 12, "directory_size")?;
        let dir_sz_usize =
            usize::try_from(directory_size).map_err(|_| Error::OutOfRange("directory_size"))?;
        if dir_sz_usize < HEADER_SIZE || dir_sz_usize > total_len {
            return Err(Error::InvalidHeader("directory_size out of bounds"));
        }

        let mut sections = [SectionDesc {
            count: 0,
            offset: 0,
        }; SECTION_COUNT];
        let mut offs = [0usize; SECTION_COUNT + 1];
        for (i, sec) in sections.iter_mut().enumerate() {
            let base = 16 + i * 8;
            let count = read_u32_le(data, base, "section count")?;
            let offset = read_u32_le(data, base + 4, "section offset")?;
            *sec = SectionDesc { count, offset };
            offs[i] = usize::try_from(offset).map_err(|_| Error::OutOfRange("section offset"))?;
        }
        offs[SECTION_COUNT] = total_len;

        if offs[0] != HEADER_SIZE {
            return Err(Error::InvalidHeader("section 0 offset must equal 0x48"));
        }
        for i in 0..SECTION_COUNT {
            if offs[i] > offs[i + 1] {
                return Err(Error::InvalidHeader("section offsets are not monotonic"));
            }
        }

        // Exact stride checks for fixed-record sections 0, 1, 2, 4.
        let fixed_strides: [(usize, usize); 4] = [
            (0, INSTRUMENT_STRIDE),
            (1, SAMPLE_STRIDE),
            (2, WAVEFORM_STRIDE),
            (4, TRACK_STRIDE),
        ];
        for (sec_idx, stride) in fixed_strides {
            let count = usize::try_from(sections[sec_idx].count)
                .map_err(|_| Error::OutOfRange("section count"))?;
            let expected = count
                .checked_mul(stride)
                .ok_or(Error::OutOfRange("section byte size overflow"))?;
            let actual = offs[sec_idx + 1]
                .checked_sub(offs[sec_idx])
                .ok_or(Error::OutOfRange("section span underflow"))?;
            if actual != expected {
                return Err(Error::InvalidHeader("section size does not match count * stride"));
            }
        }

        // Section 3: optional 4-byte pointer table to variable-sized records.
        let sec3_count =
            usize::try_from(sections[3].count).map_err(|_| Error::OutOfRange("section 3 count"))?;
        let sec3_span = offs[4]
            .checked_sub(offs[3])
            .ok_or(Error::OutOfRange("section 3 span"))?;
        if sec3_count == 0 {
            if sec3_span != 0 {
                return Err(Error::InvalidHeader("non-empty section 3 with zero count"));
            }
        } else {
            let min_ptrs = sec3_count
                .checked_mul(4)
                .ok_or(Error::OutOfRange("section 3 pointer table overflow"))?;
            if sec3_span < min_ptrs {
                return Err(Error::InvalidHeader("section 3 smaller than pointer table"));
            }
        }

        // Validate Section 2 waveform extents.
        let wf_count =
            usize::try_from(sections[2].count).map_err(|_| Error::OutOfRange("waveform count"))?;
        for i in 0..wf_count {
            let base = offs[2]
                .checked_add(i * WAVEFORM_STRIDE)
                .ok_or(Error::OutOfRange("waveform record offset"))?;
            let woff = usize::try_from(read_u32_le(data, base, "waveform offset")?)
                .map_err(|_| Error::OutOfRange("waveform offset"))?;
            let wsize = usize::try_from(read_u32_le(data, base + 4, "waveform size")?)
                .map_err(|_| Error::OutOfRange("waveform size"))?;
            let wend = woff
                .checked_add(wsize)
                .ok_or(Error::OutOfRange("waveform end overflow"))?;
            if woff < dir_sz_usize || wend > total_len {
                return Err(Error::OutOfRange("waveform extent outside data region"));
            }
        }

        // Validate Section 4 track table framing and ZTRK chunk landing magic.
        let track_count =
            usize::try_from(sections[4].count).map_err(|_| Error::OutOfRange("track count"))?;
        let mut prev_track_off: Option<usize> = None;
        for i in 0..track_count {
            let base = offs[4]
                .checked_add(i * TRACK_STRIDE)
                .ok_or(Error::OutOfRange("track record offset"))?;
            let rec = data
                .get(base..base + TRACK_STRIDE)
                .ok_or(Error::UnexpectedEof("track record"))?;
            if rec[4..8] != [0, 0, 0, 0] || rec[12..16] != [0, 0, 0, 0] {
                return Err(Error::InvalidHeader("track record reserved bytes non-zero"));
            }
            let ztrk_off = usize::try_from(read_u32_le(data, base + 8, "track ztrk_offset")?)
                .map_err(|_| Error::OutOfRange("track ztrk_offset"))?;
            if let Some(prev) = prev_track_off {
                if ztrk_off <= prev {
                    return Err(Error::InvalidHeader("track offsets not strictly increasing"));
                }
            } else if ztrk_off < offs[5] {
                return Err(Error::InvalidHeader("first track starts before track table end"));
            }
            let magic_end = ztrk_off
                .checked_add(4)
                .ok_or(Error::OutOfRange("ZTRK magic end"))?;
            if magic_end > dir_sz_usize {
                return Err(Error::OutOfRange("ZTRK offset exceeds directory_size"));
            }
            let magic = data
                .get(ztrk_off..magic_end)
                .ok_or(Error::OutOfRange("ZTRK offset out of bounds"))?;
            if magic != ZTRK_MAGIC {
                return Err(Error::InvalidHeader("track offset does not land on ZTRK magic"));
            }
            prev_track_off = Some(ztrk_off);
        }

        // Validate Section 6 keymap pointer table and keymap bounds.
        let keymap_count =
            usize::try_from(sections[6].count).map_err(|_| Error::OutOfRange("keymap count"))?;
        let km_table_bytes = keymap_count
            .checked_mul(4)
            .ok_or(Error::OutOfRange("keymap table size"))?;
        let km_table_end = offs[6]
            .checked_add(km_table_bytes)
            .ok_or(Error::OutOfRange("keymap table end"))?;
        if km_table_end > dir_sz_usize {
            return Err(Error::OutOfRange("keymap pointer table exceeds directory_size"));
        }
        for i in 0..keymap_count {
            let ptr_off = offs[6] + i * 4;
            let km_off = usize::try_from(read_u32_le(data, ptr_off, "keymap offset")?)
                .map_err(|_| Error::OutOfRange("keymap offset"))?;
            let hdr_end = km_off
                .checked_add(4)
                .ok_or(Error::OutOfRange("keymap header end"))?;
            if km_off < offs[6] || hdr_end > dir_sz_usize {
                return Err(Error::OutOfRange("keymap header outside directory"));
            }
            let note_count = usize::from(data[km_off + 1]);
            let km_end = hdr_end
                .checked_add(note_count * 2)
                .ok_or(Error::OutOfRange("keymap entries end"))?;
            if km_end > dir_sz_usize {
                return Err(Error::OutOfRange("keymap entries exceed directory_size"));
            }
        }

        Ok(Self {
            data,
            header: ZsndHeader {
                file_size,
                directory_size,
                sections,
            },
        })
    }

    /// Returns the parsed 72-byte [`ZsndHeader`].
    #[inline]
    #[must_use]
    pub const fn header(&self) -> &ZsndHeader {
        &self.header
    }

    /// Returns the full underlying bank slice.
    #[inline]
    #[must_use]
    pub const fn raw_bytes(&self) -> &'a [u8] {
        self.data
    }

    /// Returns `true` if this is a valid empty bank (0 instruments, 0 waveforms, 0 tracks).
    #[inline]
    #[must_use]
    pub const fn is_empty_bank(&self) -> bool {
        self.header.sections[0].count == 0
            && self.header.sections[2].count == 0
            && self.header.sections[4].count == 0
    }

    /// Returns the number of Section 0 instruments.
    #[inline]
    #[must_use]
    pub const fn instrument_count(&self) -> usize {
        self.header.sections[0].count as usize
    }

    /// Returns the number of Section 1 sample descriptors.
    #[inline]
    #[must_use]
    pub const fn sample_count(&self) -> usize {
        self.header.sections[1].count as usize
    }

    /// Returns the number of Section 2 waveform extents.
    #[inline]
    #[must_use]
    pub const fn waveform_count(&self) -> usize {
        self.header.sections[2].count as usize
    }

    /// Returns the number of Section 4 sequence tracks.
    #[inline]
    #[must_use]
    pub const fn track_count(&self) -> usize {
        self.header.sections[4].count as usize
    }

    /// Returns the number of Section 6 keymaps.
    #[inline]
    #[must_use]
    pub const fn keymap_count(&self) -> usize {
        self.header.sections[6].count as usize
    }

    /// Reads the `index`-th Section 0 [`InstrumentEntry`].
    #[must_use]
    pub fn instrument(&self, index: usize) -> Option<InstrumentEntry> {
        if index >= self.instrument_count() {
            return None;
        }
        let base = (self.header.sections[0].offset as usize) + index * INSTRUMENT_STRIDE;
        let rec = self.data.get(base..base + INSTRUMENT_STRIDE)?;
        Some(InstrumentEntry {
            sample_index: u16::from_le_bytes([rec[0], rec[1]]),
            pitch_scale: u16::from_le_bytes([rec[2], rec[3]]),
            volume: rec[4],
            pan: rec[5] as i8,
            attack_rate: rec[6],
            decay_rate: rec[7],
            sustain_rate: rec[8],
            release_rate: rec[9],
            sustain_level: rec[10],
            reverb_flags: rec[17],
        })
    }

    /// Reads the `index`-th Section 1 [`SampleEntry`].
    #[must_use]
    pub fn sample(&self, index: usize) -> Option<SampleEntry> {
        if index >= self.sample_count() {
            return None;
        }
        let base = (self.header.sections[1].offset as usize) + index * SAMPLE_STRIDE;
        let rec = self.data.get(base..base + SAMPLE_STRIDE)?;
        Some(SampleEntry {
            waveform_index: u16::from_le_bytes([rec[0], rec[1]]),
            base_pitch: u16::from_le_bytes([rec[2], rec[3]]),
            flags: u16::from_le_bytes([rec[4], rec[5]]),
        })
    }

    /// Reads the `index`-th Section 2 [`WaveformExtent`].
    #[must_use]
    pub fn waveform_extent(&self, index: usize) -> Option<WaveformExtent> {
        if index >= self.waveform_count() {
            return None;
        }
        let base = (self.header.sections[2].offset as usize) + index * WAVEFORM_STRIDE;
        let rec = self.data.get(base..base + WAVEFORM_STRIDE)?;
        Some(WaveformExtent {
            offset: u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]),
            size: u32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]),
        })
    }

    /// Returns the raw SPU-ADPCM byte slice for the `index`-th Section 2 waveform.
    #[must_use]
    pub fn waveform_bytes(&self, index: usize) -> Option<&'a [u8]> {
        let ext = self.waveform_extent(index)?;
        let start = ext.offset as usize;
        let end = start.checked_add(ext.size as usize)?;
        self.data.get(start..end)
    }

    /// Reads the `index`-th Section 4 [`TrackEntry`].
    #[must_use]
    pub fn track_entry(&self, index: usize) -> Option<TrackEntry> {
        if index >= self.track_count() {
            return None;
        }
        let base = (self.header.sections[4].offset as usize) + index * TRACK_STRIDE;
        let rec = self.data.get(base..base + TRACK_STRIDE)?;
        Some(TrackEntry {
            volume: rec[0],
            pan: rec[1] as i8,
            instrument_index: rec[2],
            keymap_index: rec[3],
            ztrk_offset: u32::from_le_bytes([rec[8], rec[9], rec[10], rec[11]]),
        })
    }

    /// Returns the raw `"ZTRK"` chunk slice for the `index`-th track.
    #[must_use]
    pub fn track_bytes(&self, index: usize) -> Option<&'a [u8]> {
        let entry = self.track_entry(index)?;
        let start = entry.ztrk_offset as usize;
        let end = if index + 1 < self.track_count() {
            self.track_entry(index + 1)?.ztrk_offset as usize
        } else {
            self.header.directory_size as usize
        };
        self.data.get(start..end)
    }

    /// Returns a zero-copy [`ZtrkTrackView`] for the `index`-th track.
    pub fn track_view(&self, index: usize) -> Result<ZtrkTrackView<'a>> {
        let bytes = self
            .track_bytes(index)
            .ok_or(Error::OutOfRange("track index"))?;
        ZtrkTrackView::parse(bytes)
    }

    /// Returns a zero-copy [`KeymapView`] for the `index`-th Section 6 keymap.
    #[must_use]
    pub fn keymap(&self, index: usize) -> Option<KeymapView<'a>> {
        if index >= self.keymap_count() {
            return None;
        }
        let ptr_off = (self.header.sections[6].offset as usize) + index * 4;
        let ptr_bytes = self.data.get(ptr_off..ptr_off + 4)?;
        let km_off = u32::from_le_bytes([ptr_bytes[0], ptr_bytes[1], ptr_bytes[2], ptr_bytes[3]])
            as usize;
        let base_note = *self.data.get(km_off)?;
        let note_count = *self.data.get(km_off + 1)?;
        let raw_entries = self
            .data
            .get(km_off + 4..km_off + 4 + usize::from(note_count) * 2)?;
        Some(KeymapView {
            base_note,
            note_count,
            raw_entries,
        })
    }

    /// Materializes an owned [`ZsndBank`] with all tables, waveforms, keymaps, and decoded `ZTRK` tracks.
    #[cfg(feature = "alloc")]
    pub fn to_owned_bank(&self) -> Result<ZsndBank> {
        let mut instruments = Vec::with_capacity(self.instrument_count());
        for i in 0..self.instrument_count() {
            instruments.push(
                self.instrument(i)
                    .ok_or(Error::OutOfRange("instrument index"))?,
            );
        }

        let mut samples = Vec::with_capacity(self.sample_count());
        for i in 0..self.sample_count() {
            samples.push(self.sample(i).ok_or(Error::OutOfRange("sample index"))?);
        }

        let mut waveform_extents = Vec::with_capacity(self.waveform_count());
        let mut waveforms = Vec::with_capacity(self.waveform_count());
        for i in 0..self.waveform_count() {
            let ext = self
                .waveform_extent(i)
                .ok_or(Error::OutOfRange("waveform extent"))?;
            let bytes = self
                .waveform_bytes(i)
                .ok_or(Error::OutOfRange("waveform bytes"))?;
            waveform_extents.push(ext);
            waveforms.push(bytes.to_vec());
        }

        let mut track_entries = Vec::with_capacity(self.track_count());
        let mut tracks = Vec::with_capacity(self.track_count());
        for i in 0..self.track_count() {
            let entry = self
                .track_entry(i)
                .ok_or(Error::OutOfRange("track entry"))?;
            let track = self.track_view(i)?.to_owned_track()?;
            track_entries.push(entry);
            tracks.push(track);
        }

        let mut keymaps = Vec::with_capacity(self.keymap_count());
        for i in 0..self.keymap_count() {
            let km = self.keymap(i).ok_or(Error::OutOfRange("keymap"))?;
            keymaps.push(km.to_owned_keymap());
        }

        Ok(ZsndBank {
            header: self.header,
            instruments,
            samples,
            waveform_extents,
            waveforms,
            track_entries,
            tracks,
            keymaps,
        })
    }
}

/// Result of uploading a [`ZsndBank`]'s SPU-ADPCM waveform pool into PS1 SPU RAM.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZsndUpload {
    /// Starting SPU RAM byte address of the uploaded waveform pool.
    pub base_addr: u32,
    /// Exclusive ending SPU RAM byte address of the uploaded waveform pool.
    pub end_addr: u32,
    /// SPU RAM start byte address for each Section 2 waveform.
    pub waveform_addrs: Vec<u32>,
}

/// Owned, fully decoded `ZSNDPSX ` audio bank (tables, waveforms, keymaps, and `ZTRK` tracks).
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZsndBank {
    /// Parsed 72-byte container header.
    pub header: ZsndHeader,
    /// Section 0 instrument / patch records.
    pub instruments: Vec<InstrumentEntry>,
    /// Section 1 sample descriptors.
    pub samples: Vec<SampleEntry>,
    /// Section 2 original file waveform extents.
    pub waveform_extents: Vec<WaveformExtent>,
    /// Section 2 raw SPU-ADPCM waveform payloads.
    pub waveforms: Vec<Vec<u8>>,
    /// Section 4 track metadata headers.
    pub track_entries: Vec<TrackEntry>,
    /// Decoded `ZTRK` sequence tracks corresponding 1:1 with [`Self::track_entries`].
    pub tracks: Vec<ZtrkTrack>,
    /// Section 6 keymaps / drum-maps.
    pub keymaps: Vec<Keymap>,
}

#[cfg(feature = "alloc")]
impl ZsndBank {
    /// Parses a `ZSNDPSX ` audio bank into an owned [`ZsndBank`].
    pub fn parse(data: &[u8]) -> Result<Self> {
        ZsndBankView::parse(data)?.to_owned_bank()
    }

    /// Returns `true` if this bank contains no instruments, waveforms, or tracks.
    #[inline]
    #[must_use]
    pub fn is_empty_bank(&self) -> bool {
        self.instruments.is_empty() && self.waveforms.is_empty() && self.tracks.is_empty()
    }

    /// Uploads all Section 2 SPU-ADPCM waveforms into `device`'s PS1 SPU RAM
    /// starting at [`SPU_RAM_UPLOAD_BASE`].
    pub fn upload_to_spu(&self, device: &mut Device) -> Result<ZsndUpload> {
        let mut cursor = SPU_RAM_UPLOAD_BASE as usize;
        let mut waveform_addrs = Vec::with_capacity(self.waveforms.len());

        for wf in &self.waveforms {
            // Align each waveform to 16 bytes (PS1 SPU-ADPCM block boundary).
            cursor = (cursor + 15) & !15;
            let end = cursor
                .checked_add(wf.len())
                .ok_or(Error::OutOfRange("SPU RAM address overflow"))?;
            if end > PS1_RAM_SIZE {
                return Err(Error::OutOfRange("waveform pool exceeds PS1 SPU RAM"));
            }
            if !wf.is_empty() {
                device.write_ram(cursor as u32, wf)?;
            }
            waveform_addrs.push(cursor as u32);
            cursor = end;
        }

        Ok(ZsndUpload {
            base_addr: SPU_RAM_UPLOAD_BASE,
            end_addr: cursor as u32,
            waveform_addrs,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_std_empty_bank_and_detect() {
        let mut buf = [0u8; HEADER_SIZE];
        buf[0..8].copy_from_slice(&ZSND_MAGIC);
        buf[8..12].copy_from_slice(&(HEADER_SIZE as u32).to_le_bytes());
        buf[12..16].copy_from_slice(&(HEADER_SIZE as u32).to_le_bytes());
        for i in 0..SECTION_COUNT {
            buf[20 + i * 8..24 + i * 8].copy_from_slice(&(HEADER_SIZE as u32).to_le_bytes());
        }
        assert!(detect(&buf));
        let view = ZsndBankView::parse(&buf).unwrap();
        assert!(view.is_empty_bank());
        assert_eq!(view.instrument_count(), 0);
        assert_eq!(view.sample_count(), 0);
        assert_eq!(view.waveform_count(), 0);
        assert_eq!(view.track_count(), 0);
        assert_eq!(view.keymap_count(), 0);
        assert!(view.instrument(0).is_none());
        assert!(view.track_bytes(0).is_none());
        assert!(view.keymap(0).is_none());
    }

    #[test]
    fn no_std_keymap_view_and_ztrk_directory_bound() {
        // Build a minimal stack bank: 1 track + 1 keymap + 16-byte waveform pool.
        // Header (72) + Track (16) + KeymapPtr (4) + Keymap (4 + 4) + ZTRK (7) = 107 -> dir_size = 107.
        // Wave starts at 112 (16 bytes), total = 128.
        const OFF4: usize = HEADER_SIZE;
        const OFF6: usize = OFF4 + TRACK_STRIDE; // 88
        const KM_DATA: usize = OFF6 + 4; // 92 (4 hdr + 2*2 entries = 8 bytes -> 100)
        const ZTRK_OFF: usize = KM_DATA + 8; // 100 (7 bytes -> 107)
        const DIR_SIZE: usize = ZTRK_OFF + 7; // 107
        const WAVE_OFF: usize = 112;
        const TOTAL: usize = WAVE_OFF + 16;

        let mut buf = [0u8; TOTAL];
        buf[0..8].copy_from_slice(&ZSND_MAGIC);
        buf[8..12].copy_from_slice(&(TOTAL as u32).to_le_bytes());
        buf[12..16].copy_from_slice(&(DIR_SIZE as u32).to_le_bytes());
        let secs: [(u32, u32); SECTION_COUNT] = [
            (0, HEADER_SIZE as u32),
            (0, HEADER_SIZE as u32),
            (0, HEADER_SIZE as u32),
            (0, HEADER_SIZE as u32),
            (1, OFF4 as u32),
            (0, OFF6 as u32),
            (1, OFF6 as u32),
        ];
        for (i, (c, o)) in secs.iter().enumerate() {
            buf[16 + i * 8..20 + i * 8].copy_from_slice(&c.to_le_bytes());
            buf[20 + i * 8..24 + i * 8].copy_from_slice(&o.to_le_bytes());
        }
        // Track 0 pointing to ZTRK_OFF
        buf[OFF4] = 127;
        buf[OFF4 + 2] = 0xFF;
        buf[OFF4 + 3] = 0;
        buf[OFF4 + 8..OFF4 + 12].copy_from_slice(&(ZTRK_OFF as u32).to_le_bytes());
        // Keymap 0 ptr & data (base_note=60, count=2: [(3, -2), (0xFF, 0)])
        buf[OFF6..OFF6 + 4].copy_from_slice(&(KM_DATA as u32).to_le_bytes());
        buf[KM_DATA] = 60;
        buf[KM_DATA + 1] = 2;
        buf[KM_DATA + 4] = 3;
        buf[KM_DATA + 5] = (-2i8) as u8;
        buf[KM_DATA + 6] = 0xFF;
        buf[KM_DATA + 7] = 0;
        // ZTRK chunk inside directory
        buf[ZTRK_OFF..ZTRK_OFF + 4].copy_from_slice(&ZTRK_MAGIC);
        buf[ZTRK_OFF + 4..ZTRK_OFF + 7].copy_from_slice(&[0x18, 1, 0]);
        // Put a decoy "ZTRK" in the waveform pool past directory_size
        buf[WAVE_OFF..WAVE_OFF + 4].copy_from_slice(&ZTRK_MAGIC);

        let view = ZsndBankView::parse(&buf).unwrap();
        let km = view.keymap(0).unwrap();
        assert_eq!(km.lookup(59), None);
        assert_eq!(km.lookup(60), Some((3, -200)));
        assert_eq!(km.lookup(61), None);
        assert_eq!(km.lookup(62), None);
        assert_eq!(view.track_bytes(0).unwrap().len(), 7);

        // Moving ztrk_offset into the waveform pool must be rejected even if "ZTRK" magic is there.
        buf[OFF4 + 8..OFF4 + 12].copy_from_slice(&(WAVE_OFF as u32).to_le_bytes());
        assert_eq!(
            ZsndBankView::parse(&buf).unwrap_err(),
            Error::OutOfRange("ZTRK offset exceeds directory_size")
        );
    }
}
