// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/core/MT19937RNGEngine.h
//
// A C-program for MT19937, with initialization improved 2002/2/10.
// Coded by Takuji Nishimura and Makoto Matsumoto.
// This is a faster version by taking Shawn Cokus's optimization,
// Matthe Bellew's simplification, Isaku Wada's real version.
//
// Copyright (C) 1997 - 2002, Makoto Matsumoto and Takuji Nishimura,
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//
//   1. Redistributions of source code must retain the above copyright
//   notice, this list of conditions and the following disclaimer.
//
//   2. Redistributions in binary form must reproduce the above copyright
//   notice, this list of conditions and the following disclaimer in the
//   documentation and/or other materials provided with the distribution.
//
//   3. The names of its contributors may not be used to endorse or promote
//   products derived from this software without specific prior written
//   permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
// CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
// PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
// PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
// LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
// NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//
// Any feedback is very welcome.
// http://www.math.sci.hiroshima-u.ac.jp/~m-mat/MT/emt.html

//! The Mersenne Twister, which produces the random numbers of the CPU.

pub const MERSENNE_STATE_N: usize = 624;
const MERSENNE_STATE_M: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UMASK: u32 = 0x8000_0000;
const LMASK: u32 = 0x7fff_ffff;

/// The engine in a form that can be stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mt19937Data {
    pub seed: u64,
    /// How many numbers are left before the state is mixed again.
    pub left: i32,
    pub seeded: bool,
    /// The place of the next number in the state.
    pub next: u32,
    pub state: [u32; MERSENNE_STATE_N],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mt19937(Mt19937Data);

/// Spreads the bits of a number of the state.
#[inline]
fn temper(mut y: u32) -> u32 {
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c_5680;
    y ^= (y << 15) & 0xefc6_0000;
    y ^ (y >> 18)
}

impl Mt19937 {
    /// Only the low 32 bits of the seed matter for the numbers.
    pub fn new(seed: u64) -> Mt19937 {
        let mut state = [0; MERSENNE_STATE_N];
        state[0] = seed as u32;
        for j in 1..MERSENNE_STATE_N {
            let previous = state[j - 1];
            state[j] =
                1_812_433_253u32.wrapping_mul(previous ^ (previous >> 30)).wrapping_add(j as u32);
        }
        Mt19937(Mt19937Data { seed, left: 1, seeded: true, next: 0, state })
    }

    pub fn data(&self) -> &Mt19937Data {
        &self.0
    }

    /// Continues from stored data, or returns `None` if it cannot come from an engine.
    pub fn from_data(data: Mt19937Data) -> Option<Mt19937> {
        let is_valid = data.seeded
            && (1..=MERSENNE_STATE_N as i32).contains(&data.left)
            && data.next as usize <= MERSENNE_STATE_N
            // After `left` more numbers the state is mixed, and all of them must be in it.
            && data.next as usize + data.left as usize <= MERSENNE_STATE_N + 1;
        is_valid.then_some(Mt19937(data))
    }

    pub fn seed(&self) -> u64 {
        self.0.seed
    }

    /// The next number, with 32 random bits.
    #[inline]
    pub fn random(&mut self) -> u32 {
        self.0.left -= 1;
        if self.0.left == 0 {
            self.next_state();
        }
        let y = self.0.state[self.0.next as usize];
        self.0.next += 1;
        temper(y)
    }

    /// Fills `out` with the next numbers, which is several times faster than to ask for each.
    pub fn fill(&mut self, mut out: &mut [u32]) {
        while !out.is_empty() {
            // The last of the numbers that are left is the first after the state was mixed.
            let ready = (self.0.left as usize - 1).min(out.len());
            if ready == 0 {
                out[0] = self.random();
                out = &mut out[1..];
                continue;
            }
            let (now, later) = out.split_at_mut(ready);
            let state = &self.0.state[self.0.next as usize..][..ready];
            now.iter_mut().zip(state).for_each(|(out, y)| *out = temper(*y));
            self.0.next += ready as u32;
            self.0.left -= ready as i32;
            out = later;
        }
    }

    fn next_state(&mut self) {
        const N: usize = MERSENNE_STATE_N;
        const M: usize = MERSENNE_STATE_M;
        let twist = |u: u32, v: u32| {
            (((u & UMASK) | (v & LMASK)) >> 1) ^ (if v & 1 == 1 { MATRIX_A } else { 0 })
        };
        self.0.left = N as i32;
        self.0.next = 0;
        let p = &mut self.0.state;
        for i in 0..N - M {
            p[i] = p[i + M] ^ twist(p[i], p[i + 1]);
        }
        for i in N - M..N - 1 {
            p[i] = p[i + M - N] ^ twist(p[i], p[i + 1]);
        }
        p[N - 1] = p[M - 1] ^ twist(p[N - 1], p[0]);
    }
}
