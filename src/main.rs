use clap::{Args, Parser, Subcommand};

use herro::{AlnMode, GzipDecoder};

#[cfg(feature = "inference")]
use herro::error_correction;
#[cfg(feature = "features")]
use herro::generate_features;

use jemallocator::Jemalloc;

#[global_allocator]
static GLOBAL: Jemalloc = Jemalloc;

#[derive(Parser)]
#[command(author, version, about)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    #[cfg(feature = "features")]
    #[command(about = "Subcommand used for generating features")]
    Features(FeatGenArgs),
    #[cfg(feature = "inference")]
    #[command(about = "Subcommand used for error-correcting reads")]
    Inference(InferenceArgs),
}

#[derive(Args)]
#[group(required = false, multiple = false)]
struct AlignmentsIO {
    #[arg(long, help = "Path to the folder containing *.oec.zst alignments")]
    read_alns: Option<String>,

    #[arg(
        long,
        help = "Path to the folder where *.oec.zst alignments will be saved"
    )]
    write_alns: Option<String>,
}

#[cfg(feature = "features")]
#[derive(Args)]
struct FeatGenArgs {
    #[command(flatten)]
    alns: AlignmentsIO,

    #[arg(
        short = 'w',
        default_value = "4096",
        help = "Size of the window used for target chunking (default 4096)"
    )]
    window_size: u32,

    #[arg(
        short = 't',
        default_value = "1",
        help = "Number of feature generation threads (default 1)"
    )]
    feat_gen_threads: usize,

    #[arg(
        long,
        value_enum,
        default_value = "rapidgzip",
        help = "Decoder for gzipped reads (default rapidgzip)"
    )]
    gzip_decoder: GzipDecoder,

    #[arg(help = "Path to the fastq reads (can be gzipped)")]
    reads: String,

    #[arg(help = "Path to the folder where features will be stored")]
    output: String,
}

#[cfg(feature = "inference")]
#[derive(Args)]
struct InferenceArgs {
    #[command(flatten)]
    alns: AlignmentsIO,

    #[arg(
        short = 'w',
        default_value = "4096",
        help = "Size of the window used for target chunking (default 4096)"
    )]
    window_size: u32,

    #[arg(
        short = 't',
        default_value = "1",
        help = "Number of feature generation threads per device (default 1)"
    )]
    feat_gen_threads: usize,

    #[arg(short = 'm', help = "Path to the model file")]
    model: String,

    #[arg(
        short = 'd',
        value_delimiter = ',',
        default_value = "0",
        help = "List of cuda devices in format d0,d1... (e.g 0,1,3) (default 0)"
    )]
    devices: Vec<usize>,

    #[arg(
        short = 'b',
        help = "Batch size per device. B=64 recommended for 40 GB GPU cards."
    )]
    batch_size: usize,

    #[arg(
        short = 'c',
        default_value = "",
        help = "Path to a cluster of reads."
    )]
    cluster : String,

    #[arg(
        long,
        value_enum,
        default_value = "rapidgzip",
        help = "Decoder for gzipped reads (default rapidgzip)"
    )]
    gzip_decoder: GzipDecoder,

    #[arg(help = "Path to the fastq reads (can be gzipped)")]
    reads: String,

    #[arg(help = "Path to the corrected reads")]
    output: String,
}

fn main() {
    // Disable cuBLASLt's process-wide heuristics cache; its lock serialises the per-GPU
    // inference threads. libcublasLt reads this variable lazily on first use, so it must be
    // set here, before any thread is spawned or any CUDA work is done.
    #[cfg(feature = "inference")]
    std::env::set_var("CUBLASLT_HEURISTICS_CACHE_CAPACITY", "0");

    let cli = Cli::parse();

    match cli.command {
        #[cfg(feature = "features")]
        Commands::Features(args) => {
            let mode = match (args.alns.read_alns, args.alns.write_alns) {
                (None, None) => AlnMode::None,
                (Some(p), None) => AlnMode::Read(p),
                (None, Some(p)) => AlnMode::Write(p),
                _ => unreachable!(),
            };

            generate_features(
                args.reads,
                args.output,
                args.feat_gen_threads,
                args.window_size,
                mode,
                args.gzip_decoder,
            );
        }
        #[cfg(feature = "inference")]
        Commands::Inference(args) => {
            let mode = match (args.alns.read_alns, args.alns.write_alns) {
                (None, None) => AlnMode::None,
                (Some(p), None) => AlnMode::Read(p),
                (None, Some(p)) => AlnMode::Write(p),
                _ => unreachable!(),
            };

            error_correction(
                args.reads,
                &args.model,
                args.output,
                &args.cluster,
                args.feat_gen_threads,
                args.window_size,
                args.devices,
                args.batch_size,
                mode,
                args.gzip_decoder,
            );
        }
    }
}
