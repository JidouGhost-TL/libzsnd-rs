// SPDX-License-Identifier: MIT OR Apache-2.0

//! `ZTRK` sequence chunk parser and event iterator.
//!
//! Each `ZTRK` chunk begins with the 4-byte ASCII magic `"ZTRK"`, followed
//! immediately by packed variable-length sequence events. Each event begins
//! with a 1-byte header:
//!
//! - Bits `7..3` (`hdr & 0xF8`): 5-bit opcode (`0x00`, `0x08`, `0x10`, `0x18`,
//!   `0x20`, `0x28`, `0x30`, `0x38`, `0x40`, or extended prefix `0xF8`).
//! - Bits `2..0` (`hdr & 0x07`): timing mode encoding `(delta_ticks, duration_ticks)`:
//!   - `0`: `delta = 0`, `dur = 0`
//!   - `1`: `delta = 0`, `dur = u8`
//!   - `2`: `delta = 0`, `dur = u32le`
//!   - `3`: `delta = u8`, `dur = 0`
//!   - `4`: `delta = u8`, `dur = u8`
//!   - `5`: `delta = u8`, `dur = u32le`
//!   - `6`: `delta = u32le`, `dur = 0`
//!   - `7`: `delta = u32le`, `dur = u32le`
//!
//! Default tick resolution is 1,000 ticks/second (1 ms/tick) stepped at 60 Hz.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::{Error, Result};

/// 4-byte ASCII magic at the start of every `ZTRK` sequence chunk.
pub const ZTRK_MAGIC: [u8; 4] = *b"ZTRK";

/// Decoded `ZTRK` sequence command.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ZtrkCommand {
    /// Opcode `0x00`: Note on with explicit 7-bit velocity (`0..=127`).
    NoteOn {
        /// MIDI-style note number (`60` = middle C / unity pitch shift).
        note: u8,
        /// Note velocity (`0..=127`); also updates running velocity.
        velocity: u8,
    },
    /// Opcode `0x08`: Note on reusing the track's running velocity.
    NoteOnRunning {
        /// MIDI-style note number (`60` = middle C / unity pitch shift).
        note: u8,
    },
    /// Opcode `0x10`: Track controller update.
    ///
    /// Verified controller numbers:
    /// - `0`: Expression / sub-volume (`0..=127`, default `127`)
    /// - `1`: Signed pan (`i8` as `u8`, `-127..=+127`)
    /// - `2`, `3`: No-op
    /// - `4`: Instrument / program select (`0xFF` clears instrument)
    /// - `5`: Keymap select (`0xFF` clears keymap)
    Controller {
        /// Controller index (`0..=5` in the standard runtime).
        controller: u8,
        /// Controller value byte.
        value: u8,
    },
    /// Opcode `0x18`: Meta / marker event (`kind == 1` is End-of-Track / loop).
    Meta {
        /// Meta event kind (`1` = end of track).
        kind: u8,
        /// Meta event argument byte.
        arg: u8,
    },
    /// Opcode `0x30`: Jump / loop to a byte offset relative to `ztrk + 4`.
    Jump {
        /// Byte offset from the start of the event stream (`ztrk + 4`).
        target_offset: u32,
    },
    /// Opcodes `0x20`, `0x28`, `0x38`, `0x40`: Zero-operand no-op commands.
    Nop {
        /// Raw masked opcode byte (`hdr & 0xF8`).
        opcode: u8,
    },
}

/// A single decoded `ZTRK` event with its stream offset and timing fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ZtrkEvent {
    /// Byte offset of this event relative to the start of the event stream (`ztrk + 4`).
    pub offset: u32,
    /// Delta delay in ticks before executing this event.
    pub delta_ticks: u32,
    /// Event duration in ticks (used by `NoteOn` / `NoteOnRunning`).
    pub duration_ticks: u32,
    /// Decoded command payload.
    pub command: ZtrkCommand,
}

/// Zero-copy view of a `ZTRK` sequence chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZtrkTrackView<'a> {
    /// Raw event bytecode slice after the 4-byte `"ZTRK"` magic.
    stream: &'a [u8],
}

impl<'a> ZtrkTrackView<'a> {
    /// Parses a `ZTRK` chunk starting with `"ZTRK"`.
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        if data.len() < 4 {
            return Err(Error::UnexpectedEof("ZTRK magic"));
        }
        if data[..4] != ZTRK_MAGIC {
            return Err(Error::InvalidMagic);
        }
        Ok(Self { stream: &data[4..] })
    }

    /// Returns the raw event bytecode slice (excluding the 4-byte `"ZTRK"` magic).
    #[inline]
    #[must_use]
    pub const fn stream(&self) -> &'a [u8] {
        self.stream
    }

    /// Returns an iterator that decodes every event in the track stream.
    #[inline]
    #[must_use]
    pub const fn events(&self) -> ZtrkEventIter<'a> {
        ZtrkEventIter {
            stream: self.stream,
            pos: 0,
            halted: false,
        }
    }

    /// Materializes an owned [`ZtrkTrack`] by decoding all events up to
    /// End-of-Track (`Meta { kind: 1, .. }`) or the end of the slice.
    #[cfg(feature = "alloc")]
    pub fn to_owned_track(&self) -> Result<ZtrkTrack> {
        let mut events = Vec::new();
        for ev in self.events() {
            events.push(ev?);
        }
        Ok(ZtrkTrack { events })
    }
}

/// Streaming zero-copy iterator over [`ZtrkEvent`]s in a `ZTRK` chunk.
#[derive(Debug, Clone)]
pub struct ZtrkEventIter<'a> {
    stream: &'a [u8],
    pos: usize,
    halted: bool,
}

impl<'a> ZtrkEventIter<'a> {
    #[inline]
    fn read_u8(&mut self, ctx: &'static str) -> Result<u8> {
        let byte = *self.stream.get(self.pos).ok_or(Error::UnexpectedEof(ctx))?;
        self.pos += 1;
        Ok(byte)
    }

    #[inline]
    fn read_u32_le(&mut self, ctx: &'static str) -> Result<u32> {
        let end = self.pos.checked_add(4).ok_or(Error::OutOfRange(ctx))?;
        let slice = self
            .stream
            .get(self.pos..end)
            .ok_or(Error::UnexpectedEof(ctx))?;
        self.pos = end;
        Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    }

    fn decode_next(&mut self) -> Result<ZtrkEvent> {
        let offset = u32::try_from(self.pos).map_err(|_| Error::OutOfRange("ZTRK event offset"))?;
        let hdr = self.read_u8("ZTRK event header")?;
        let mut opcode = hdr & 0xF8;
        let timing_mode = hdr & 0x07;

        let (delta_ticks, duration_ticks) = match timing_mode {
            0 => (0, 0),
            1 => (0, u32::from(self.read_u8("ZTRK dur8")?)),
            2 => (0, self.read_u32_le("ZTRK dur32")?),
            3 => (u32::from(self.read_u8("ZTRK dt8")?), 0),
            4 => {
                let dt = u32::from(self.read_u8("ZTRK dt8")?);
                let dur = u32::from(self.read_u8("ZTRK dur8")?);
                (dt, dur)
            }
            5 => {
                let dt = u32::from(self.read_u8("ZTRK dt8")?);
                let dur = self.read_u32_le("ZTRK dur32")?;
                (dt, dur)
            }
            6 => (self.read_u32_le("ZTRK dt32")?, 0),
            7 => {
                let dt = self.read_u32_le("ZTRK dt32")?;
                let dur = self.read_u32_le("ZTRK dur32")?;
                (dt, dur)
            }
            _ => unreachable!(),
        };

        let mut extended = false;
        let mut ext_params = [0u8; 4];
        if opcode == 0xF8 {
            extended = true;
            opcode = self.read_u8("ZTRK extended opcode")?;
            let mut modes = self.read_u8("ZTRK extended param modes")?;
            for slot in &mut ext_params {
                let mode = modes & 0x03;
                match mode {
                    0 => {}
                    1 => {
                        *slot = self.read_u8("ZTRK extended param byte")?;
                    }
                    2 => {
                        let _ = self.read_u8("ZTRK extended param3[0]")?;
                        let _ = self.read_u8("ZTRK extended param3[1]")?;
                        *slot = self.read_u8("ZTRK extended param3[2]")?;
                    }
                    3 => {
                        let _ = self.read_u8("ZTRK extended reg index")?;
                    }
                    _ => unreachable!(),
                }
                modes >>= 2;
            }
        }

        let command = match opcode {
            0x00 => {
                let (note, velocity) = if extended {
                    (ext_params[0], ext_params[1])
                } else {
                    (
                        self.read_u8("ZTRK note")?,
                        self.read_u8("ZTRK velocity")?,
                    )
                };
                ZtrkCommand::NoteOn { note, velocity }
            }
            0x08 => {
                let note = if extended {
                    ext_params[0]
                } else {
                    self.read_u8("ZTRK running note")?
                };
                ZtrkCommand::NoteOnRunning { note }
            }
            0x10 => {
                let (controller, value) = if extended {
                    (ext_params[0], ext_params[1])
                } else {
                    (
                        self.read_u8("ZTRK controller")?,
                        self.read_u8("ZTRK controller value")?,
                    )
                };
                ZtrkCommand::Controller { controller, value }
            }
            0x18 => {
                let (kind, arg) = if extended {
                    (ext_params[0], ext_params[1])
                } else {
                    (
                        self.read_u8("ZTRK meta kind")?,
                        self.read_u8("ZTRK meta arg")?,
                    )
                };
                if kind == 1 {
                    self.halted = true;
                }
                ZtrkCommand::Meta { kind, arg }
            }
            0x20 | 0x28 | 0x38 | 0x40 => ZtrkCommand::Nop { opcode },
            0x30 => {
                let target_offset = if extended {
                    u32::from_le_bytes(ext_params)
                } else {
                    self.read_u32_le("ZTRK jump target")?
                };
                ZtrkCommand::Jump { target_offset }
            }
            _ => {
                return Err(Error::InvalidHeader("unknown ZTRK opcode"));
            }
        };

        Ok(ZtrkEvent {
            offset,
            delta_ticks,
            duration_ticks,
            command,
        })
    }
}

impl Iterator for ZtrkEventIter<'_> {
    type Item = Result<ZtrkEvent>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.halted || self.pos >= self.stream.len() {
            return None;
        }
        let item = self.decode_next();
        if item.is_err() {
            self.halted = true;
        }
        Some(item)
    }
}

/// Owned, decoded `ZTRK` sequence track.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZtrkTrack {
    /// Decoded events in stream order.
    pub events: Vec<ZtrkEvent>,
}

#[cfg(feature = "alloc")]
impl ZtrkTrack {
    /// Parses a `ZTRK` chunk into an owned [`ZtrkTrack`].
    pub fn parse(data: &[u8]) -> Result<Self> {
        ZtrkTrackView::parse(data)?.to_owned_track()
    }

    /// Resolves a byte offset (relative to `ztrk + 4`) into an index in [`Self::events`].
    #[inline]
    #[must_use]
    pub fn event_index_for_offset(&self, target_offset: u32) -> Option<usize> {
        self.events
            .binary_search_by_key(&target_offset, |ev| ev.offset)
            .ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_std_ztrk_view_and_extended_f8_modes() {
        // Extended 0xF8 event format:
        //   hdr = 0xF8 | timing_mode, real_opcode, modes (4x 2-bit: 0=0B, 1=1B, 2=3B take last, 3=1B reg->0)
        #[rustfmt::skip]
        let raw: &[u8] = &[
            b'Z', b'T', b'R', b'K',
            // 1) Extended NoteOn (opcode 0x00), timing 1 (dur8=42), modes: slot0=1(1B note=60), slot1=2(3B -> last=110), slot2=0, slot3=0
            // modes = 0b00_00_10_01 = 0x09
            0xF8 | 1, 42, 0x00, 0x09, 60, 0xAA, 0xBB, 110,
            // 2) Extended Controller (opcode 0x10), timing 3 (dt8=10), modes: slot0=3(reg->0), slot1=1(val=80), slot2=0, slot3=0
            // modes = 0b00_00_01_11 = 0x07
            0xF8 | 3, 10, 0x10, 0x07, 0x05, 80,
            // 3) Extended Jump (opcode 0x30), timing 0, modes: all 4 slots mode 1 (0x55) -> target_offset = 0x04030201
            0xF8, 0x30, 0x55, 0x01, 0x02, 0x03, 0x04,
            // 4) Standard Meta EOT
            0x18, 1, 0,
        ];

        let view = ZtrkTrackView::parse(raw).unwrap();
        let mut iter = view.events();

        let e0 = iter.next().unwrap().unwrap();
        assert_eq!(e0.offset, 0);
        assert_eq!(e0.duration_ticks, 42);
        assert_eq!(
            e0.command,
            ZtrkCommand::NoteOn {
                note: 60,
                velocity: 110
            }
        );

        let e1 = iter.next().unwrap().unwrap();
        assert_eq!(e1.delta_ticks, 10);
        assert_eq!(
            e1.command,
            ZtrkCommand::Controller {
                controller: 0,
                value: 80
            }
        );

        let e2 = iter.next().unwrap().unwrap();
        assert_eq!(
            e2.command,
            ZtrkCommand::Jump {
                target_offset: 0x0403_0201
            }
        );

        let e3 = iter.next().unwrap().unwrap();
        assert_eq!(e3.command, ZtrkCommand::Meta { kind: 1, arg: 0 });
        assert!(iter.next().is_none());
    }

    #[test]
    fn no_std_ztrk_rejects_truncated_and_invalid_opcodes() {
        assert_eq!(ZtrkTrackView::parse(b"ZTR").unwrap_err(), Error::UnexpectedEof("ZTRK magic"));
        assert_eq!(ZtrkTrackView::parse(b"NOPE").unwrap_err(), Error::InvalidMagic);

        // Truncated 0xF8 mode 2 operand
        let trunc = ZtrkTrackView::parse(&[b'Z', b'T', b'R', b'K', 0xF8, 0x00, 0x02, 0xAA]).unwrap();
        assert!(trunc.events().next().unwrap().is_err());

        // Unknown opcode 0x50
        let bad_op = ZtrkTrackView::parse(&[b'Z', b'T', b'R', b'K', 0x50]).unwrap();
        assert_eq!(
            bad_op.events().next().unwrap().unwrap_err(),
            Error::InvalidHeader("unknown ZTRK opcode")
        );
    }
}
