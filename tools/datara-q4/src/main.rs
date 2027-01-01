use datara_q4::{pack_f32le, unpack_f32le};
use std::env;
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;

fn usage() -> &'static str {
    "Usage:\n  datara-q4 pack <input.f32le> <output.dtaq4> <shape> [block_size]\n  datara-q4 unpack <input.dtaq4> <output.f32le>\n\nShape is comma-separated, for example 4096,8192."
}

fn parse_shape(raw: &str) -> Result<Vec<usize>, String> {
    raw.split(',').map(|part| {
        part.parse::<usize>().map_err(|_| format!("invalid shape dimension: {part}"))
    }).collect()
}

fn run() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let command = args.next().ok_or_else(|| usage().to_owned())?;
    match command.as_str() {
        "pack" => {
            let input = args.next().ok_or_else(|| usage().to_owned())?;
            let output = args.next().ok_or_else(|| usage().to_owned())?;
            let shape_raw = args.next().ok_or_else(|| usage().to_owned())?;
            let shape = parse_shape(&shape_raw)?;
            let block_size = args.next().map(|value| value.parse::<usize>()
                .map_err(|_| format!("invalid block_size: {value}")))
                .transpose()?.unwrap_or(256);
            if args.next().is_some() { return Err(usage().to_owned()); }
            if Path::new(&output).exists() { return Err(format!("refusing to overwrite {output}")); }
            let source = File::open(&input).map_err(|error| format!("open {input}: {error}"))?;
            let destination = File::create(&output).map_err(|error| format!("create {output}: {error}"))?;
            let mut writer = BufWriter::new(destination);
            let header = pack_f32le(&mut BufReader::new(source), &mut writer, &shape, block_size)
                .map_err(|error| format!("pack failed: {error}"))?;
            writer.flush().map_err(|error| format!("flush {output}: {error}"))?;
            writer.get_ref().sync_all().map_err(|error| format!("sync {output}: {error}"))?;
            println!("packed {} parameters into {}", header.parameter_count, output);
        }
        "unpack" => {
            let input = args.next().ok_or_else(|| usage().to_owned())?;
            let output = args.next().ok_or_else(|| usage().to_owned())?;
            if args.next().is_some() { return Err(usage().to_owned()); }
            if Path::new(&output).exists() { return Err(format!("refusing to overwrite {output}")); }
            let source = File::open(&input).map_err(|error| format!("open {input}: {error}"))?;
            let destination = File::create(&output).map_err(|error| format!("create {output}: {error}"))?;
            let mut writer = BufWriter::new(destination);
            let header = unpack_f32le(&mut BufReader::new(source), &mut writer)
                .map_err(|error| format!("unpack failed: {error}"))?;
            writer.flush().map_err(|error| format!("flush {output}: {error}"))?;
            writer.get_ref().sync_all().map_err(|error| format!("sync {output}: {error}"))?;
            println!("unpacked {} parameters with shape {:?} into {}", header.parameter_count, header.shape, output);
        }
        "help" | "--help" | "-h" => println!("{}", usage()),
        _ => return Err(usage().to_owned()),
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(2);
    }
}
