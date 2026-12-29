//! Zero-dependency CSV reader/writer and structured JSON serializer built on `std`.

use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Cursor, Write};
use std::path::Path;

use crate::error::{DidimpError, Result};

/// Configuration for reading CSV files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CsvReadOptions {
    /// Field delimiter byte (default `b','`).
    pub delimiter: u8,
    /// Whether the first non-empty record is a header row (default `true`).
    pub has_header: bool,
    /// Trim leading and trailing ASCII whitespace from unquoted fields (default `true`).
    pub trim_fields: bool,
}

impl Default for CsvReadOptions {
    fn default() -> Self {
        Self {
            delimiter: b',',
            has_header: true,
            trim_fields: true,
        }
    }
}

/// In-memory tabular representation of a parsed CSV document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvTable {
    /// Column names (empty if `has_header` was `false`).
    pub headers: Vec<String>,
    /// Data rows, each of uniform length matching the column count.
    pub rows: Vec<Vec<String>>,
}

impl CsvTable {
    /// Finds the zero-based index of a column by exact header name.
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.headers.iter().position(|h| h == name)
    }

    /// Returns the number of data rows.
    pub fn nrows(&self) -> usize {
        self.rows.len()
    }

    /// Returns the number of columns.
    pub fn ncols(&self) -> usize {
        if !self.headers.is_empty() {
            self.headers.len()
        } else {
            self.rows.first().map_or(0, Vec::len)
        }
    }

    /// Extracts a string column by header name as borrowed `&str` slices.
    pub fn column_str(&self, name: &str) -> Result<Vec<&str>> {
        let col = self
            .column_index(name)
            .ok_or_else(|| DidimpError::ParseError {
                line: Some(1),
                message: format!("column '{name}' not found in CSV header"),
            })?;
        Ok(self.rows.iter().map(|r| r[col].as_str()).collect())
    }

    /// Extracts and parses a finite `f64` column by header name.
    pub fn column_f64(&self, name: &str) -> Result<Vec<f64>> {
        let col = self
            .column_index(name)
            .ok_or_else(|| DidimpError::ParseError {
                line: Some(1),
                message: format!("column '{name}' not found in CSV header"),
            })?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (idx, row) in self.rows.iter().enumerate() {
            let line = if self.headers.is_empty() {
                idx + 1
            } else {
                idx + 2
            };
            let v = row[col]
                .parse::<f64>()
                .map_err(|_| DidimpError::ParseError {
                    line: Some(line),
                    message: format!("failed to parse f64 in column '{name}': '{}'", row[col]),
                })?;
            if !v.is_finite() {
                return Err(DidimpError::NonFiniteValue {
                    context: format!("column '{name}' at line {line}"),
                });
            }
            out.push(v);
        }
        Ok(out)
    }

    /// Extracts and parses an `i64` column by header name (accepting integer-valued float literals such as `"2014.0"`).
    pub fn column_i64(&self, name: &str) -> Result<Vec<i64>> {
        let col = self
            .column_index(name)
            .ok_or_else(|| DidimpError::ParseError {
                line: Some(1),
                message: format!("column '{name}' not found in CSV header"),
            })?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (idx, row) in self.rows.iter().enumerate() {
            let line = if self.headers.is_empty() {
                idx + 1
            } else {
                idx + 2
            };
            let raw = &row[col];
            if let Ok(v) = raw.parse::<i64>() {
                out.push(v);
            } else if let Ok(f) = raw.parse::<f64>() {
                if f.is_finite()
                    && f.fract() == 0.0
                    && f >= (i64::MIN as f64)
                    && f <= (i64::MAX as f64)
                {
                    out.push(f as i64);
                } else {
                    return Err(DidimpError::ParseError {
                        line: Some(line),
                        message: format!("non-integer float in i64 column '{name}': '{raw}'"),
                    });
                }
            } else {
                return Err(DidimpError::ParseError {
                    line: Some(line),
                    message: format!("failed to parse i64 in column '{name}': '{raw}'"),
                });
            }
        }
        Ok(out)
    }
}

/// Streams a CSV file from disk record-by-record using RFC-4180 quoting rules without
/// retaining all rows in memory. Returns the parsed header vector (empty if `has_header` is `false`).
pub fn stream_csv<F>(path: &Path, options: CsvReadOptions, mut on_row: F) -> Result<Vec<String>>
where
    F: FnMut(usize, &[String]) -> Result<()>,
{
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(64 * 1024, file);
    stream_csv_reader(reader, options, &mut on_row)
}

/// Reads and parses a CSV file from disk using RFC-4180 quoting rules.
pub fn read_csv(path: &Path, options: CsvReadOptions) -> Result<CsvTable> {
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(64 * 1024, file);
    read_csv_reader(reader, options)
}

/// Parses CSV content from an in-memory string using RFC-4180 quoting rules.
pub fn read_csv_str(content: &str, options: CsvReadOptions) -> Result<CsvTable> {
    let cursor = Cursor::new(content.as_bytes());
    read_csv_reader(cursor, options)
}

fn read_csv_reader<R: BufRead>(reader: R, options: CsvReadOptions) -> Result<CsvTable> {
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut cb = |_line_no: usize, record: &[String]| -> Result<()> {
        rows.push(record.to_vec());
        Ok(())
    };
    let headers = stream_csv_reader(reader, options, &mut cb)?;
    Ok(CsvTable { headers, rows })
}

fn stream_csv_reader<R, F>(
    mut reader: R,
    options: CsvReadOptions,
    on_row: &mut F,
) -> Result<Vec<String>>
where
    R: BufRead,
    F: FnMut(usize, &[String]) -> Result<()>,
{
    if options.delimiter == b'"' || options.delimiter == b'\n' || options.delimiter == b'\r' {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "delimiter",
            reason: "CSV delimiter cannot be quote or newline".to_string(),
        });
    }

    let mut headers: Vec<String> = Vec::new();
    let mut expected_cols: Option<usize> = None;

    let mut line_buf = String::new();
    let mut line_no: usize = 0;
    let mut is_first_line = true;

    let mut current_record: Vec<String> = Vec::new();
    let mut field_buf = String::new();
    let mut in_quotes = false;
    let mut field_was_quoted = false;
    let mut record_start_line: usize = 1;

    loop {
        line_buf.clear();
        let bytes_read = reader.read_line(&mut line_buf)?;
        if bytes_read == 0 {
            if in_quotes {
                return Err(DidimpError::ParseError {
                    line: Some(record_start_line),
                    message: "unterminated quoted field at end of CSV".to_string(),
                });
            }
            break;
        }
        line_no += 1;

        // Strip trailing line terminator (\r\n or \n) while preserving embedded newlines inside quotes.
        let had_crlf = line_buf.ends_with("\r\n");
        let had_lf = line_buf.ends_with('\n');
        let slice = if had_crlf {
            &line_buf[..line_buf.len() - 2]
        } else if had_lf {
            &line_buf[..line_buf.len() - 1]
        } else {
            &line_buf[..]
        };

        let slice = if is_first_line {
            is_first_line = false;
            slice.strip_prefix('\u{FEFF}').unwrap_or(slice)
        } else {
            slice
        };

        if !in_quotes {
            if slice.is_empty() {
                continue;
            }
            record_start_line = line_no;
            current_record.clear();
            field_buf.clear();
            field_was_quoted = false;
        }

        let bytes = slice.as_bytes();
        let mut i = 0usize;
        let mut at_field_start = !in_quotes;

        while i < bytes.len() {
            let b = bytes[i];
            if in_quotes {
                if b == b'"' {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                        field_buf.push('"');
                        i += 2;
                    } else {
                        in_quotes = false;
                        i += 1;
                    }
                } else {
                    // Advance by full UTF-8 char.
                    let ch = slice[i..]
                        .chars()
                        .next()
                        .ok_or_else(|| DidimpError::ParseError {
                            line: Some(line_no),
                            message: "invalid UTF-8 boundary".to_string(),
                        })?;
                    field_buf.push(ch);
                    i += ch.len_utf8();
                }
            } else if at_field_start && b == b'"' {
                in_quotes = true;
                field_was_quoted = true;
                at_field_start = false;
                i += 1;
            } else if at_field_start && options.trim_fields && (b == b' ' || b == b'\t') {
                // Tentatively buffer whitespace in case field is not quoted; if quote follows, discard leading ws.
                let mut j = i;
                while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'"' {
                    in_quotes = true;
                    field_was_quoted = true;
                    at_field_start = false;
                    i = j + 1;
                } else {
                    field_buf.push_str(&slice[i..j]);
                    at_field_start = false;
                    i = j;
                }
            } else if b == options.delimiter {
                let value = finalize_field(&field_buf, field_was_quoted, options.trim_fields);
                current_record.push(value);
                field_buf.clear();
                field_was_quoted = false;
                at_field_start = true;
                i += 1;
            } else if field_was_quoted {
                // Only optional trailing ASCII whitespace is permitted after a closing quote before delimiter.
                if b == b' ' || b == b'\t' {
                    i += 1;
                } else {
                    return Err(DidimpError::ParseError {
                        line: Some(line_no),
                        message: format!(
                            "unexpected character '{}' after closing quote",
                            b as char
                        ),
                    });
                }
            } else {
                let ch = slice[i..]
                    .chars()
                    .next()
                    .ok_or_else(|| DidimpError::ParseError {
                        line: Some(line_no),
                        message: "invalid UTF-8 boundary".to_string(),
                    })?;
                field_buf.push(ch);
                at_field_start = false;
                i += ch.len_utf8();
            }
        }

        if in_quotes {
            field_buf.push('\n');
            continue;
        }

        let value = finalize_field(&field_buf, field_was_quoted, options.trim_fields);
        current_record.push(value);
        field_buf.clear();
        field_was_quoted = false;

        if options.has_header && headers.is_empty() && expected_cols.is_none() {
            expected_cols = Some(current_record.len());
            headers = std::mem::take(&mut current_record);
        } else {
            match expected_cols {
                None => {
                    expected_cols = Some(current_record.len());
                }
                Some(exp) if current_record.len() != exp => {
                    return Err(DidimpError::ParseError {
                        line: Some(record_start_line),
                        message: format!(
                            "expected {} columns, found {}",
                            exp,
                            current_record.len()
                        ),
                    });
                }
                Some(_) => {}
            }
            on_row(record_start_line, &current_record)?;
            current_record.clear();
        }
    }

    Ok(headers)
}

fn finalize_field(raw: &str, was_quoted: bool, trim_fields: bool) -> String {
    if !was_quoted && trim_fields {
        raw.trim_matches(|c: char| c == ' ' || c == '\t')
            .to_string()
    } else {
        raw.to_string()
    }
}

/// Writes a [`CsvTable`] to disk using RFC-4180 quoting rules.
pub fn write_csv(path: &Path, table: &CsvTable) -> Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::with_capacity(64 * 1024, file);
    if !table.headers.is_empty() {
        write_csv_record(&mut writer, &table.headers)?;
    }
    for row in &table.rows {
        write_csv_record(&mut writer, row)?;
    }
    writer.flush()?;
    Ok(())
}

fn write_csv_record<W: Write>(writer: &mut W, fields: &[String]) -> Result<()> {
    for (idx, field) in fields.iter().enumerate() {
        if idx > 0 {
            writer.write_all(b",")?;
        }
        let needs_quote = field
            .bytes()
            .any(|b| b == b',' || b == b'"' || b == b'\n' || b == b'\r');
        if needs_quote {
            writer.write_all(b"\"")?;
            for ch in field.chars() {
                if ch == '"' {
                    writer.write_all(b"\"\"")?;
                } else {
                    let mut buf = [0u8; 4];
                    let encoded = ch.encode_utf8(&mut buf);
                    writer.write_all(encoded.as_bytes())?;
                }
            }
            writer.write_all(b"\"")?;
        } else {
            writer.write_all(field.as_bytes())?;
        }
    }
    writer.write_all(b"\n")?;
    Ok(())
}

/// Minimal zero-dependency JSON value tree for deterministic CLI and benchmark serialization.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON 64-bit signed integer.
    Int(i64),
    /// JSON IEEE-754 floating-point number (non-finite values serialize as `null`).
    Float(f64),
    /// JSON UTF-8 string.
    String(String),
    /// JSON ordered array.
    Array(Vec<JsonValue>),
    /// JSON ordered key-value object (preserving insertion order).
    Object(Vec<(String, JsonValue)>),
}

/// Serializes a [`JsonValue`] to a compact single-line JSON string.
pub fn to_json_string(value: &JsonValue) -> String {
    let mut out = String::new();
    write_json(value, &mut out, None, 0);
    out
}

/// Serializes a [`JsonValue`] to a pretty-printed multi-line JSON string.
pub fn to_json_pretty(value: &JsonValue, indent: usize) -> String {
    let mut out = String::new();
    write_json(value, &mut out, Some(indent), 0);
    out
}

fn write_json(value: &JsonValue, out: &mut String, indent: Option<usize>, depth: usize) {
    match value {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(true) => out.push_str("true"),
        JsonValue::Bool(false) => out.push_str("false"),
        JsonValue::Int(v) => {
            let _ = write!(out, "{v}");
        }
        JsonValue::Float(v) => {
            if !v.is_finite() {
                out.push_str("null");
            } else {
                let norm = if *v == 0.0 { 0.0 } else { *v };
                let _ = write!(out, "{norm}");
            }
        }
        JsonValue::String(s) => write_json_escaped_str(s, out),
        JsonValue::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                if let Some(ind) = indent {
                    out.push('\n');
                    push_spaces(out, (depth + 1) * ind);
                }
                write_json(item, out, indent, depth + 1);
            }
            if let Some(ind) = indent {
                out.push('\n');
                push_spaces(out, depth * ind);
            }
            out.push(']');
        }
        JsonValue::Object(entries) => {
            if entries.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (idx, (k, v)) in entries.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                if let Some(ind) = indent {
                    out.push('\n');
                    push_spaces(out, (depth + 1) * ind);
                }
                write_json_escaped_str(k, out);
                if indent.is_some() {
                    out.push_str(": ");
                } else {
                    out.push(':');
                }
                write_json(v, out, indent, depth + 1);
            }
            if let Some(ind) = indent {
                out.push('\n');
                push_spaces(out, depth * ind);
            }
            out.push('}');
        }
    }
}

fn push_spaces(out: &mut String, n: usize) {
    for _ in 0..n {
        out.push(' ');
    }
}

fn write_json_escaped_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_csv_rfc4180_and_typed_columns() -> Result<()> {
        let csv_raw = "\u{FEFF}unit,year,outcome,note\r\n\
                       \"State, A\",2014.0,3.25,\"quoted \"\"text\"\"\nline2\"\r\n\
                       State_B , 2015 , -1.5 , plain \r\n";
        let table = read_csv_str(csv_raw, CsvReadOptions::default())?;
        assert_eq!(table.headers, vec!["unit", "year", "outcome", "note"]);
        assert_eq!(table.nrows(), 2);
        assert_eq!(table.column_str("unit")?, vec!["State, A", "State_B"]);
        assert_eq!(table.column_i64("year")?, vec![2014, 2015]);
        assert_eq!(table.column_f64("outcome")?, vec![3.25, -1.5]);
        assert_eq!(table.column_str("note")?[0], "quoted \"text\"\nline2");

        let obj = JsonValue::Object(vec![
            (
                "name".to_string(),
                JsonValue::String("didimp\t\"rs\"".to_string()),
            ),
            ("count".to_string(), JsonValue::Int(42)),
            ("neg_zero".to_string(), JsonValue::Float(-0.0)),
            ("non_finite".to_string(), JsonValue::Float(f64::NAN)),
            (
                "vals".to_string(),
                JsonValue::Array(vec![JsonValue::Bool(true), JsonValue::Null]),
            ),
        ]);
        let s = to_json_string(&obj);
        assert_eq!(
            s,
            "{\"name\":\"didimp\\t\\\"rs\\\"\",\"count\":42,\"neg_zero\":0,\"non_finite\":null,\"vals\":[true,null]}"
        );
        let pretty = to_json_pretty(&obj, 2);
        assert!(pretty.contains("\n  \"name\": \"didimp\\t\\\"rs\\\"\""));
        Ok(())
    }
}
