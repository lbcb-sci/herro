#[cfg(feature = "inference")]
use crossbeam_channel::unbounded;
use crossbeam_channel::{Receiver, Sender};
use glob::glob;
use rustc_hash::FxHashMap as HashMap;
use rustc_hash::FxHashSet as HashSet;
use zstd::stream::AutoFinishEncoder;
use zstd::Encoder;

use std::fmt;

use std::fs::create_dir_all;
use std::fs::File;
use std::io;
use std::io::prelude::*;
use std::io::BufReader;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
#[cfg(feature = "inference")]
use std::thread;

use crate::aligners::{cigar_to_string, CigarOp};
use crate::haec_io::bytes_to_u32;
use crate::haec_io::HAECRecord;
use crate::mm2;

use crate::pbars::PBarNotification;
use crate::AlnMode;
use crate::LINE_ENDING;
use crate::READS_BATCH_SIZE;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strand {
    Forward,
    Reverse,
}

impl fmt::Display for Strand {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let s = match self {
            Self::Forward => '+',
            Self::Reverse => '-',
        };

        write!(f, "{}", s)
    }
}

#[derive(Debug, Clone)]
pub struct Overlap {
    pub qid: u32,
    pub qlen: u32,
    pub qstart: u32,
    pub qend: u32,
    pub strand: Strand,
    pub tid: u32,
    pub tlen: u32,
    pub tstart: u32,
    pub tend: u32,
}

impl Overlap {
    pub fn new(
        qid: u32,
        qlen: u32,
        qstart: u32,
        qend: u32,
        strand: Strand,
        tid: u32,
        tlen: u32,
        tstart: u32,
        tend: u32,
    ) -> Self {
        Overlap {
            qid,
            qlen,
            qstart,
            qend,
            strand,
            tid,
            tlen,
            tstart,
            tend,
        }
    }

    pub fn return_other_id(&self, id: u32) -> u32 {
        if self.qid == id {
            return self.tid;
        } else {
            return self.qid;
        }
    }
}

#[derive(Debug)]
pub struct Alignment {
    pub overlap: Overlap,
    pub cigar: Vec<u8>,
}

impl Alignment {
    pub fn new(overlap: Overlap, cigar: Vec<u8>) -> Self {
        Alignment { overlap, cigar }
    }
}

impl PartialEq for Overlap {
    fn eq(&self, other: &Self) -> bool {
        self.qid == other.qid
            && self.qstart == other.qstart
            && self.qend == other.qend
            && self.strand == other.strand
            && self.tid == other.tid
            && self.tstart == other.tstart
            && self.tend == other.tend
    }
}

impl Eq for Overlap {}

/// Index of the last `b'\t'` in `s`, testing 8 bytes at a time from the end.
fn rfind_tab(s: &[u8]) -> Option<usize> {
    const TABS: u64 = u64::from_ne_bytes([b'\t'; 8]);
    const LO: u64 = u64::from_ne_bytes([0x01; 8]);
    const HI: u64 = u64::from_ne_bytes([0x80; 8]);

    let mut end = s.len();
    while end >= 8 {
        let x = u64::from_ne_bytes(s[end - 8..end].try_into().unwrap()) ^ TABS;
        if (x.wrapping_sub(LO) & !x & HI) != 0 {
            break; // s[end - 8..end] contains a tab
        }
        end -= 8;
    }
    s[..end].iter().rposition(|&c| c == b'\t')
}

pub fn parse_paf(
    mut reader: impl BufRead,
    name_to_id: &HashMap<&[u8], u32>,
    core: &Option<HashSet<String>>,
    mut alns_writer: Option<&mut AutoFinishEncoder<BufWriter<File>>>,
) -> HashMap<u32, Vec<Alignment>> {
    //let mut reader = BufReader::new(read);

    let mut buffer = Vec::new();
    let mut processed = HashSet::default();
    // Last query name and its lookup result (consecutive lines usually share the query).
    let mut last_qname: Vec<u8> = Vec::new();
    let mut last_qid = name_to_id.get(&last_qname[..]).copied();

    //let mut alignments = Vec::new();
    let mut tid_to_alns = HashMap::default();
    while let Ok(len) = reader.read_until(LINE_ENDING, &mut buffer) {
        if len == 0 {
            break;
        }

        let mut data = buffer[..len - 1].split(|&c| c == b'\t');

        let qname = data.next().unwrap();
        if qname != &last_qname[..] {
            last_qid = name_to_id.get(qname).copied();
            last_qname.clear();
            last_qname.extend_from_slice(qname);
        }
        let qid = match last_qid {
            Some(qid) => qid,
            None => {
                buffer.clear();
                continue;
            }
        };
        let qlen = bytes_to_u32(data.next().unwrap());
        let qstart = bytes_to_u32(data.next().unwrap());
        let qend = bytes_to_u32(data.next().unwrap());

        let strand = match data.next().unwrap()[0] {
            b'+' => Strand::Forward,
            b'-' => Strand::Reverse,
            _ => panic!("Invalid strand character."),
        };
        let tstr = data.next().unwrap();
        if let Some(core) = core {
            if !core.contains(std::str::from_utf8(tstr).unwrap()) {
                buffer.clear();
                continue;
            }
        }
        let tid = match name_to_id.get(tstr) {
            Some(tid) => *tid,
            None => {
                buffer.clear();
                continue;
            }
        };

        let tlen: u32 = bytes_to_u32(data.next().unwrap());
        let tstart: u32 = bytes_to_u32(data.next().unwrap());
        let tend: u32 = bytes_to_u32(data.next().unwrap());

        // Same slice as `data.last().unwrap()`: a 10th field must exist, the last field follows the last tab.
        data.next().unwrap();
        let line = &buffer[..len - 1];
        let cigar = &line[rfind_tab(line).unwrap() + 1..][5..];
        //let cigar = parse_cigar(&cigar[5..]);

        if tid == qid {
            // Cannot have self-overlaps
            buffer.clear();
            continue;
        }

        if !processed.insert((qid, tid)) {
            buffer.clear();
            continue; // We assume the first overlap between two reads is the best one
        }

        let overlap = Overlap::new(qid, qlen, qstart, qend, strand, tid, tlen, tstart, tend);
        let alignment = Alignment::new(overlap, cigar.to_owned());
        tid_to_alns
            .entry(tid)
            .or_insert_with(|| Vec::new())
            .push(alignment);

        if let Some(ref mut aw) = alns_writer {
            aw.write_all(&buffer[..len]).unwrap();
        }

        buffer.clear();
    }

    tid_to_alns
}

#[allow(dead_code)]
pub(crate) fn print_alignments(alignments: &[Alignment], reads: &[HAECRecord]) {
    for aln in alignments {
        println!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            std::str::from_utf8(&reads[aln.overlap.qid as usize].id).unwrap(),
            aln.overlap.qlen,
            aln.overlap.qstart,
            aln.overlap.qend,
            aln.overlap.strand,
            std::str::from_utf8(&reads[aln.overlap.tid as usize].id).unwrap(),
            aln.overlap.tlen,
            aln.overlap.tstart,
            aln.overlap.tend,
            cigar_to_string(&aln.cigar),
        )
    }
}

#[allow(dead_code)]
fn parse_cigar(cigar: &[u8]) -> Vec<CigarOp> {
    //let n_ops = cigar.iter().filter(|c| c.is_ascii_alphabetic()).count();
    let n_ops = cigar.len() / 2;
    let mut ops = Vec::with_capacity(n_ops);

    let mut l = 0;
    for &c in cigar {
        if c.is_ascii_digit() {
            l = l * 10 + (c - b'0') as u32;
        } else {
            match c {
                b'M' => ops.push(CigarOp::Match(l)),
                b'I' => ops.push(CigarOp::Insertion(l)),
                b'D' => ops.push(CigarOp::Deletion(l)),
                _ => panic!("Invalid CIGAR character."),
            }

            l = 0;
        }
    }

    ops
}

pub(crate) fn generate_batches<'a, P, T>(
    reads: &'a [HAECRecord],
    name_to_id: &'a HashMap<&[u8], u32>,
    reads_path: P,
    threads: usize,
    alns_path: Option<T>,
) -> impl Iterator<Item = HashMap<u32, Vec<Alignment>>> + 'a
where
    P: AsRef<Path>,
    P: 'a,
    T: AsRef<Path> + 'a,
{
    if let Some(ref ap) = alns_path {
        create_dir_all(ap).unwrap();
    }

    reads
        .chunks(READS_BATCH_SIZE)
        .enumerate()
        .map(move |(batch_idx, batch)| {
            let mm2_out = BufReader::new(mm2::call_mm2(batch, &reads_path, threads));

            let mut writer = alns_path.as_ref().map(|ap| {
                let batch_path = ap.as_ref().join(format!("{batch_idx}.oec.zst"));
                let file = File::create(batch_path).unwrap();
                let mut w = Encoder::new(BufWriter::new(file), 0).unwrap().auto_finish();

                // Write header
                writeln!(&mut w, "{}", batch.len()).unwrap();
                batch.iter().for_each(|r| {
                    writeln!(&mut w, "{}", std::str::from_utf8(&r.id).unwrap()).unwrap()
                });

                w
            });

            parse_paf(mm2_out, &name_to_id, &None, writer.as_mut())
        })
}

#[cfg(feature = "inference")]
pub(crate) const PREFETCH_CHUNK_SIZE: usize = 64 * 1024 * 1024;

/// First batch file (glob order) decompressed by a background thread into chunks.
pub(crate) struct PrefetchedBatch {
    path: PathBuf,
    chunks: Receiver<io::Result<Vec<u8>>>,
}

#[cfg(feature = "inference")]
pub(crate) fn prefetch_first_batch<P: AsRef<Path>>(batches: P) -> Option<PrefetchedBatch> {
    let g = batches.as_ref().join("*.oec.zst");
    let path = glob(g.to_str().unwrap()).unwrap().next()?.unwrap();

    let (sender, chunks) = unbounded();
    let file = File::open(&path).unwrap();
    thread::spawn(move || {
        // Same reader as read_batches, so the decoder sees the same read sizes
        let mut reader = BufReader::with_capacity(65_536, zstd::Decoder::new(file).unwrap());
        let mut chunk = Vec::with_capacity(PREFETCH_CHUNK_SIZE);
        loop {
            let available = match reader.fill_buf() {
                Ok(available) => available,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    if !chunk.is_empty() {
                        let _ = sender.send(Ok(chunk));
                    }
                    let _ = sender.send(Err(e));
                    return;
                }
            };
            if available.is_empty() {
                break;
            }

            let n = available.len().min(PREFETCH_CHUNK_SIZE - chunk.len());
            chunk.extend_from_slice(&available[..n]);
            reader.consume(n);

            if chunk.len() == PREFETCH_CHUNK_SIZE {
                if sender.send(Ok(chunk)).is_err() {
                    return;
                }
                chunk = Vec::with_capacity(PREFETCH_CHUNK_SIZE);
            }
        }
        if !chunk.is_empty() {
            let _ = sender.send(Ok(chunk));
        }
    });

    Some(PrefetchedBatch { path, chunks })
}

/// Reads the prefetched chunks in order, dropping each one once consumed.
struct ChunkReader {
    chunks: Receiver<io::Result<Vec<u8>>>,
    chunk: Vec<u8>,
    pos: usize,
}

impl Read for ChunkReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.fill_buf()?.read(buf)?;
        self.consume(n);
        Ok(n)
    }
}

impl BufRead for ChunkReader {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if self.pos == self.chunk.len() {
            if let Ok(chunk) = self.chunks.recv() {
                self.chunk = chunk?;
                self.pos = 0;
            }
        }
        Ok(&self.chunk[self.pos..])
    }

    fn consume(&mut self, amt: usize) {
        self.pos += amt;
    }
}

fn read_batch(
    mut reader: impl BufRead,
    name_to_id: &HashMap<&[u8], u32>,
    core: &Option<HashSet<String>>,
) -> HashMap<u32, Vec<Alignment>> {
    // Read number of target reads
    let mut buf = Vec::new();
    let len = reader.read_until(LINE_ENDING, &mut buf).unwrap();
    let n_targets = buf[..len - 1]
        .iter()
        .fold(0, |acc, &d| acc * 10 + (d - b'0') as u32);

    let _tids: HashSet<_> = (0..n_targets)
        .filter_map(|_| {
            buf.clear();
            let len = reader.read_until(LINE_ENDING, &mut buf).unwrap();

            name_to_id.get(&buf[..len - 1]).copied()
        })
        .collect();

    parse_paf(&mut reader, name_to_id, core, None)
}

pub(crate) fn read_batches<'a, P>(
    name_to_id: &'a HashMap<&[u8], u32>,
    core: &'a Option<HashSet<String>>,
    batches: P,
    mut first_batch: Option<PrefetchedBatch>,
) -> impl Iterator<Item = HashMap<u32, Vec<Alignment>>> + 'a
where
    P: AsRef<Path>,
    P: 'a,
{
    let g = batches.as_ref().join("*.oec.zst");
    glob(g.to_str().unwrap()).unwrap().map(move |p| {
        let p = p.unwrap();
        match first_batch.take().filter(|f| f.path == p) {
            Some(prefetched) if prefetched.path == p => {
                let reader = ChunkReader {
                    chunks: prefetched.chunks,
                    chunk: Vec::new(),
                    pos: 0,
                };
                read_batch(reader, name_to_id, core)
            }
            _ => {
                let reader = {
                    let file = File::open(p).unwrap();
                    let reader = zstd::Decoder::new(file).unwrap();
                    BufReader::with_capacity(65_536, reader)
                };
                read_batch(reader, name_to_id, core)
            }
        }
    })
}

pub(crate) fn alignment_reader<T: AsRef<Path>, U: AsRef<Path>>(
    reads: &[HAECRecord],
    reads_path: &T,
    core: &Option<HashSet<String>>,
    aln_mode: AlnMode<U>,
    n_threads: usize,
    first_batch: Option<PrefetchedBatch>,
    alns_sender: Sender<(u32, Vec<Alignment>)>,
    pbar_sender: Sender<PBarNotification>,
) {
    let name_to_id: HashMap<_, _> = reads
        .iter()
        .enumerate()
        .map(|(i, e)| (&*e.id, i as u32))
        .collect();

    let batches: Box<dyn Iterator<Item = HashMap<u32, Vec<Alignment>>>> = match aln_mode {
        AlnMode::None => {
            let batches = generate_batches(&reads, &name_to_id, &reads_path, n_threads, None::<T>);
            Box::new(batches)
        }
        AlnMode::Read(path) => {
            let batches = read_batches(&name_to_id, &core, path, first_batch);
            Box::new(batches)
        }
        AlnMode::Write(path) => {
            let batches = generate_batches(&reads, &name_to_id, &reads_path, n_threads, Some(path));
            Box::new(batches)
        }
    };

    for alignments in batches {
        /*let mut read_to_alns = HashMap::default();
        alignments.into_iter().for_each(|aln| {
            if tids.contains(&aln.overlap.tid) {
                read_to_alns
                    .entry(aln.overlap.tid)
                    .or_insert_with(|| Vec::new())
                    .push(aln);
            }
        });*/

        // Notify pbar about the batch size
        pbar_sender
            .send(PBarNotification::BatchLen(alignments.len() as u64))
            .unwrap();

        alignments.into_iter().for_each(|example| {
            alns_sender.send(example).unwrap();
        });
    }
}

/*pub(crate) fn aln_reader_worker<T, U>(
    reads: &[HAECRecord],
    reads_path: &T,
    aln_mode: AlnMode<U>,
    n_threads: usize,
    alns_sender: Sender<(u32, Vec<Alignment>)>,
) where
    T: AsRef<Path>,
    U: AsRef<Path>,
{
    let name_to_id: HashMap<_, _> = reads
        .iter()
        .enumerate()
        .map(|(i, e)| (&*e.id, i as u32))
        .collect();

    let path = match aln_mode {
        AlnMode::Read(p) => p,
        _ => unreachable!(),
    };

    let g = path.as_ref().join("*.oec.zst");
    let mut alignments = Vec::new();
    glob(g.to_str().unwrap()).unwrap().for_each(|p| {
        let mut reader = {
            let file = File::open(p.unwrap()).unwrap();
            let reader = zstd::Decoder::new(file).unwrap();
            BufReader::with_capacity(65_536, reader)
        };

        // Read number of target reads
        let mut buf = Vec::new();
        let len = reader.read_until(LINE_ENDING, &mut buf).unwrap();
        let n_targets = buf[..len - 1]
            .iter()
            .fold(0, |acc, &d| acc * 10 + (d - b'0') as u32);

        let tids: HashSet<_> = (0..n_targets)
            .map(|_| {
                buf.clear();
                let len = reader.read_until(LINE_ENDING, &mut buf).unwrap();

                *name_to_id.get(&buf[..len - 1]).unwrap()
            })
            .collect();

        parse_paf(&mut reader, &name_to_id, None, &mut alignments);

        let mut read_to_alns = HashMap::default();
        alignments.drain(..).for_each(|aln| {
            if tids.contains(&aln.overlap.tid) {
                read_to_alns
                    .entry(aln.overlap.tid)
                    .or_insert_with(|| Vec::new())
                    .push(aln);
            }
        });

        read_to_alns.into_iter().for_each(|example| {
            //println!("Aln reader: {}", alns_sender.len());
            alns_sender.send(example).unwrap();
        });
    });
}*/
