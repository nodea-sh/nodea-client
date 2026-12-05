//! Partial-file names (§9.2): `{stem}.layers-{first}-{last}-of-{n}.gguf`.
//!
//! `first`/`last` are inclusive (D8), so a half-open `[start, end)` becomes
//! `first = start`, `last = end - 1`. Each number is zero-padded to the width
//! of `n` so files sort in range order. The name is only a hint for humans and
//! the cache scan; the header's `nodea.*` keys are what the code trusts (§9.5).

/// The inclusive layer span a partial name encodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NameRange {
    /// Inclusive first layer.
    pub first: u32,
    /// Inclusive last layer.
    pub last: u32,
    /// Total layers in the whole model.
    pub n: u32,
}

impl NameRange {
    /// Build from a half-open `[start, end)` and the whole model's layer count.
    pub fn from_half_open(start: u32, end: u32, n: u32) -> Self {
        Self {
            first: start,
            last: end.saturating_sub(1),
            n,
        }
    }

    /// Back to a half-open `[start, end)`.
    pub fn to_half_open(self) -> (u32, u32) {
        (self.first, self.last + 1)
    }
}

fn digits(n: u32) -> usize {
    n.to_string().len()
}

/// The partial file name for `stem` (the original file's stem, without the
/// `.gguf` extension) and a range.
pub fn partial_file_name(stem: &str, range: NameRange) -> String {
    let w = digits(range.n);
    format!(
        "{stem}.layers-{:0w$}-{:0w$}-of-{:0w$}.gguf",
        range.first,
        range.last,
        range.n,
        w = w
    )
}

/// Parse a partial file name back into its stem and range, or `None` if it is
/// not a `*.layers-{first}-{last}-of-{n}.gguf` name.
pub fn parse_partial_file_name(name: &str) -> Option<(String, NameRange)> {
    let body = name.strip_suffix(".gguf")?;
    // Split off the trailing `.layers-...` segment, keeping the stem (which may
    // itself contain dots). Search from the right for the marker.
    let marker = ".layers-";
    let idx = body.rfind(marker)?;
    let stem = &body[..idx];
    if stem.is_empty() {
        return None;
    }
    let rest = &body[idx + marker.len()..]; // "{first}-{last}-of-{n}"
    let (span, n) = rest.rsplit_once("-of-")?;
    let (first, last) = span.split_once('-')?;
    let first: u32 = parse_padded(first)?;
    let last: u32 = parse_padded(last)?;
    let n: u32 = parse_padded(n)?;
    if first > last || last >= n {
        return None;
    }
    Some((stem.to_string(), NameRange { first, last, n }))
}

/// A run of ASCII digits, possibly zero-padded, that fits a `u32`.
fn parse_padded(s: &str) -> Option<u32> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

/// The stem of a `.gguf` file name (the part before `.gguf`).
pub fn gguf_stem(file_name: &str) -> Option<&str> {
    file_name.strip_suffix(".gguf")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_open_to_inclusive_and_back() {
        let r = NameRange::from_half_open(0, 40, 80);
        assert_eq!((r.first, r.last, r.n), (0, 39, 80));
        assert_eq!(r.to_half_open(), (0, 40));

        let tail = NameRange::from_half_open(40, 80, 80);
        assert_eq!((tail.first, tail.last), (40, 79));
        assert_eq!(tail.to_half_open(), (40, 80));
    }

    #[test]
    fn names_match_the_spec_examples() {
        assert_eq!(
            partial_file_name(
                "Llama-3.3-70B-Instruct-Q4_K_M",
                NameRange::from_half_open(0, 40, 80)
            ),
            "Llama-3.3-70B-Instruct-Q4_K_M.layers-00-39-of-80.gguf"
        );
        assert_eq!(
            partial_file_name(
                "Llama-3.3-70B-Instruct-Q4_K_M",
                NameRange::from_half_open(40, 80, 80)
            ),
            "Llama-3.3-70B-Instruct-Q4_K_M.layers-40-79-of-80.gguf"
        );
        assert_eq!(
            partial_file_name("Qwen3-0.6B-Q8_0", NameRange::from_half_open(0, 14, 28)),
            "Qwen3-0.6B-Q8_0.layers-00-13-of-28.gguf"
        );
    }

    #[test]
    fn padding_follows_the_digit_count_of_n() {
        // n = 9 -> one digit, no padding.
        assert_eq!(
            partial_file_name("m", NameRange::from_half_open(0, 5, 9)),
            "m.layers-0-4-of-9.gguf"
        );
        // n = 100 -> three digits.
        assert_eq!(
            partial_file_name("m", NameRange::from_half_open(0, 10, 100)),
            "m.layers-000-009-of-100.gguf"
        );
    }

    #[test]
    fn parse_is_the_inverse_of_format() {
        for (stem, start, end, n) in [
            ("Llama-3.3-70B-Instruct-Q4_K_M", 0u32, 40u32, 80u32),
            ("Qwen3-0.6B-Q8_0", 14, 28, 28),
            ("model.with.dots", 3, 7, 12),
            ("m", 0, 5, 9),
        ] {
            let range = NameRange::from_half_open(start, end, n);
            let name = partial_file_name(stem, range);
            let (got_stem, got_range) = parse_partial_file_name(&name).expect(&name);
            assert_eq!(got_stem, stem, "{name}");
            assert_eq!(got_range, range, "{name}");
            assert_eq!(got_range.to_half_open(), (start, end), "{name}");
        }
    }

    #[test]
    fn whole_file_names_are_not_partial() {
        assert!(parse_partial_file_name("Llama-3.2-1B-Q4_K_M.gguf").is_none());
        assert!(parse_partial_file_name("model.gguf").is_none());
    }

    #[test]
    fn malformed_partial_names_are_rejected() {
        for bad in [
            ".layers-0-3-of-8.gguf",   // empty stem
            "m.layers-of-8.gguf",      // missing span
            "m.layers-3-1-of-8.gguf",  // first > last
            "m.layers-0-8-of-8.gguf",  // last >= n
            "m.layers-0-x-of-8.gguf",  // non-digit
            "m.layers-0-3-of-8.ggufx", // wrong extension
        ] {
            assert!(parse_partial_file_name(bad).is_none(), "{bad} parsed");
        }
    }
}
