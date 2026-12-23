// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced torchgen/code_template.py

//! Turns generated lines into readable source.

const WIDTH: usize = 100;

/// Collects lines of code. Their indentation follows from the brackets when the text is
/// finished, so that the code that writes them need not care.
#[derive(Default)]
pub struct Writer {
    text: String,
}

impl Writer {
    /// Adds one or more lines.
    pub fn line(&mut self, text: impl AsRef<str>) {
        self.text.push_str(text.as_ref());
        self.text.push('\n');
    }

    pub fn doc(&mut self, text: impl AsRef<str>) {
        for line in text.as_ref().lines() {
            self.line(if line.is_empty() { "///".to_owned() } else { format!("/// {line}") });
        }
    }

    /// Adds `head(items) tail`, with one item per line if it would be too long.
    pub fn call(&mut self, head: &str, items: &[String], tail: &str) {
        let line = format!("{head}({}){tail}", items.join(", "));
        if line.len() + 8 <= WIDTH || items.is_empty() {
            self.line(line);
            return;
        }
        self.line(format!("{head}("));
        for item in items {
            self.line(format!("{item},"));
        }
        self.line(format!("){tail}"));
    }

    pub fn finish(self) -> String {
        indent(&self.text)
    }
}

/// Indents every line by one step for each earlier line that opened brackets which are still open.
fn indent(text: &str) -> String {
    let mut result = String::with_capacity(text.len() * 5 / 4);
    // How many brackets each of those lines left open.
    let mut open: Vec<usize> = Vec::new();
    let close = |open: &mut Vec<usize>, mut count: usize| {
        while let Some(last) = open.last_mut().filter(|_| count > 0) {
            let closed = count.min(*last);
            *last -= closed;
            count -= closed;
            if *last == 0 {
                open.pop();
            }
        }
    };
    for line in text.lines().map(str::trim) {
        if line.is_empty() {
            // No empty line at the start of a block.
            if !result.ends_with("{\n") {
                result.push('\n');
            }
            continue;
        }
        let closing = line.bytes().take_while(|b| matches!(b, b'}' | b')' | b']')).count();
        close(&mut open, closing);
        for _ in 0..open.len() {
            result.push_str("    ");
        }
        result.push_str(line);
        result.push('\n');
        if line.starts_with("//") {
            continue;
        }
        let rest = balance(&line[closing..]);
        match usize::try_from(rest) {
            Ok(0) => {}
            Ok(opened) => open.push(opened),
            Err(_) => close(&mut open, rest.unsigned_abs()),
        }
    }
    result
}

/// Opening minus closing brackets, outside of strings.
fn balance(line: &str) -> isize {
    let mut balance = 0;
    let mut is_string = false;
    let mut is_escaped = false;
    for b in line.bytes() {
        if is_string {
            is_string = is_escaped || b != b'"';
            is_escaped = !is_escaped && b == b'\\';
            continue;
        }
        match b {
            b'"' => is_string = true,
            b'{' | b'(' | b'[' => balance += 1,
            b'}' | b')' | b']' => balance -= 1,
            _ => {}
        }
    }
    balance
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brackets_give_the_indentation() {
        let mut writer = Writer::default();
        writer.line("fn f() {");
        writer.line("");
        writer.line("g(\"({\\\"\", 1);");
        let arguments = ["a".repeat(60), "b".repeat(60)];
        writer.call("h", &arguments, ";");
        for line in ["Some(Arc::new(S {", "a,", "}))", "}"] {
            writer.line(line);
        }
        let expected = format!(
            "fn f() {{\n    g(\"({{\\\"\", 1);\n    h(\n        {},\n        {},\n    );\n    \
             Some(Arc::new(S {{\n        a,\n    }}))\n}}\n",
            arguments[0], arguments[1]
        );
        assert_eq!(writer.finish(), expected);
    }
}
