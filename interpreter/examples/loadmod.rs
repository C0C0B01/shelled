use shelled_interpreter::interpreter::Interpreter;
use shelled_interpreter::macho::load_dylib;

fn main() {
    let path = std::env::args().nth(1).expect("path arg");
    let data = std::fs::read(&path).unwrap();
    let mut it = Interpreter::new();
    it.max_steps = 5_000_000;
    match load_dylib(&mut it, &path, &data) {
        Ok(img) => {
            println!("loaded: {} exports, {} constructors", img.exports.len(), img.constructors.len());
            for (i, c) in img.constructors.iter().enumerate() {
                match it.call_function(*c, &[0, 0]) {
                    Ok(v) => println!("ctor {i} ok -> {v:#x}"),
                    Err(e) => println!("ctor {i} FAILED: {e}"),
                }
            }
            println!("log lines so far: {:?}", &it.log_lines[..it.log_lines.len().min(10)]);
        }
        Err(e) => println!("LOAD FAILED: {e}"),
    }
}
