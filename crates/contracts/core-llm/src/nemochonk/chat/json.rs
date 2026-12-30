//! Match Python json.dumps(ensure_ascii=False) without touching strings or
//! sorting nested properties. Commas and colons inside quoted fields are data.

use std::io::{self, Write};

use serde::Serialize;
use serde_json::ser::{Formatter, Serializer};

struct Spaced;

impl Formatter for Spaced {
    fn begin_array_value<W: Write + ?Sized>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_key<W: Write + ?Sized>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        self.begin_array_value(writer, first)
    }

    fn begin_object_value<W: Write + ?Sized>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(b": ")
    }

    fn write_f64<W: Write + ?Sized>(&mut self, writer: &mut W, value: f64) -> io::Result<()> {
        // Python uses scientific notation below 1e-4 and from 1e16, and
        // always gives the exponent a sign and at least two digits.
        let magnitude = value.abs();
        if magnitude != 0. && !(1e-4..1e16).contains(&magnitude) {
            let spelling = format!("{value:e}");
            let (mantissa, exp) = spelling.split_once('e').expect("scientific notation");
            let exponent = exp.parse::<i32>().expect("finite exponent");
            write!(writer, "{mantissa}e{exponent:+03}")
        } else {
            write!(writer, "{value:?}")
        }
    }
}

pub(super) fn dump(value: &impl Serialize) -> crate::Result<String> {
    let mut out = Vec::new();
    value
        .serialize(&mut Serializer::with_formatter(&mut out, Spaced))
        .map_err(|e| crate::Error::InvalidRequest(format!("NemoChonk JSON: {e}")))?;
    String::from_utf8(out).map_err(|e| crate::Error::InvalidRequest(e.to_string()))
}

#[test]
fn spacing_and_exponents_preserve_user_data() {
    let payload = serde_json::json!({"z": ["夜:a,b", 1.0, 1e-5, 1e16], "a": true});
    assert_eq!(
        dump(&payload).unwrap(),
        r#"{"z": ["夜:a,b", 1.0, 1e-05, 1e+16], "a": true}"#
    );
}
