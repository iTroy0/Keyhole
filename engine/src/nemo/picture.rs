//! Pictures in the text: at a picture's places the rows that the encoder made of it, those of its breaks among them, stand where
//! the embeddings of the places' tokens would. They are a run's input and nothing else of the model knows of them: the attention
//! turns nothing by position, and what a text carries sums up a picture's places as any others. So the bits are the same however
//! the runs cut a picture, and going back into one needs its rows again and no more. The place of its end has no row of the
//! encoder's: there the mark's own embedding stands.

use super::Nemo;
use super::plan::{Buf, Slice};
use crate::gpu::bytes;
use crate::mistral::{IMG, IMG_BREAK, PICTURE};
use crate::model::Picture;
use std::io;
use std::ops::Range;

impl Nemo {
    /// The pictures of the text, in order and apart, for the runs from here on, until the next call. A place already run keeps what it
    /// was run with, and a picture all of whose rows are run may come without them.
    pub(super) fn see(&mut self, pictures: Vec<Picture>) {
        let apart = pictures.windows(2).all(|w| w[0].at + PICTURE.places([w[0].nx, w[0].ny]) <= w[1].at);
        let whole = |p: &Picture| {
            let rows = PICTURE.rows([p.nx, p.ny]);
            p.rows.len() == rows * self.shape.width || p.rows.is_empty() && p.at + rows <= self.pos
        };
        assert!(apart && pictures.iter().all(whole), "pictures out of order, or rows of another size than their grids");
        self.pictures = pictures;
    }

    /// Where the text's pictures stand that begin before its end: [first place, columns, rows] each.
    pub(super) fn pictures_held(&self) -> Vec<[usize; 3]> {
        self.pictures.iter().filter(|p| p.at < self.pos).map(|p| [p.at, p.nx, p.ny]).collect()
    }

    /// Refuses tokens of a prompt that stand from the text's end on, where they are not what its pictures have there: a picture's token
    /// without a row above all. Its own embedding is all but zero, and the model would calmly say that it sees no picture.
    pub(super) fn shown(&self, tokens: &[u32]) -> io::Result<()> {
        for (&token, s) in tokens.iter().zip(self.pos..) {
            let before = self.pictures.partition_point(|p| p.at <= s);
            let row = before > 0 && self.places(&self.pictures[before - 1]).contains(&s);
            if row != (token == IMG) && !(row && token == IMG_BREAK) {
                let what = if row { format!("a row of a picture stands at position {s}, and token {token} there") } else { format!("a picture's token stands at position {s}, and no picture") };
                return Err(io::Error::new(io::ErrorKind::InvalidInput, what));
            }
        }
        Ok(())
    }

    /// The places of a picture that have a row.
    fn places(&self, p: &Picture) -> Range<usize> {
        p.at..p.at + p.rows.len() / self.shape.width
    }

    /// `Buf::Embed` for a run of `tokens` from the text's end on. Every place that fills it for a run does so here.
    pub(super) fn embedded(&mut self, tokens: &[u32]) -> io::Result<()> {
        let row = 4 * self.shape.width;
        let run = self.pos..self.pos + tokens.len();
        let shown: Vec<Range<usize>> = self.pictures.iter().map(|p| self.places(p)).collect();
        self.exec.ended(); // nothing of the run before reads its embeddings any more
        let embed = self.exec.host(Slice { buf: Buf::Embed, at: 0, bytes: (tokens.len() * row) as u64 });
        self.embed.rows(tokens, embed)?;
        for (p, places) in self.pictures.iter().zip(shown) {
            let (from, to) = (places.start.max(run.start), places.end.min(run.end));
            if from < to {
                embed[(from - run.start) * row..(to - run.start) * row].copy_from_slice(&bytes(&p.rows)[(from - p.at) * row..(to - p.at) * row]);
            }
        }
        Ok(())
    }
}
