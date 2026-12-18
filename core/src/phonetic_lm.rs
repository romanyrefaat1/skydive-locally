use std::collections::HashMap;
use std::path::Path;

/// Lightweight phonetic key (simplified Metaphone) for <1ms homophone & live-UI matching.
pub fn phonetic_key(word: &str) -> String {
    let clean: String = word
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if clean.is_empty() {
        return String::new();
    }

    // Strip common silent prefixes
    let s = if clean.starts_with("kn") || clean.starts_with("gn") || clean.starts_with("wr") {
        &clean[1..]
    } else if clean.starts_with("wh") {
        // "wh" -> "w"
        &clean
    } else {
        &clean
    };

    let bytes = s.as_bytes();
    let mut out = String::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i] as char;
        let next = bytes.get(i + 1).copied().map(|b| b as char);

        // Collapse consecutive duplicates (except 'c')
        if next == Some(c) && c != 'c' {
            i += 1;
            continue;
        }

        match c {
            'a' | 'e' | 'i' | 'o' | 'u' | 'y' => {
                if i == 0 {
                    out.push('A');
                }
            }
            'b' => {
                if !(i == bytes.len() - 1 && i > 0 && bytes[i - 1] == b'm') {
                    out.push('P');
                }
            }
            'c' => {
                if next == Some('h') {
                    out.push('X');
                    i += 1;
                } else if matches!(next, Some('e' | 'i' | 'y')) {
                    out.push('S');
                } else {
                    out.push('K');
                }
            }
            'd' => {
                if next == Some('g') {
                    out.push('J');
                    i += 1;
                } else {
                    out.push('T');
                }
            }
            'f' | 'v' => out.push('F'),
            'g' => {
                if next == Some('h') {
                    // silent 'gh' in "right", "high"
                    i += 1;
                } else if matches!(next, Some('e' | 'i' | 'y')) {
                    out.push('J');
                } else {
                    out.push('K');
                }
            }
            'h' => {
                if i == 0 || matches!(next, Some('a' | 'e' | 'i' | 'o' | 'u')) {
                    out.push('H');
                }
            }
            'j' => out.push('J'),
            'k' => out.push('K'),
            'l' => out.push('L'),
            'm' => out.push('M'),
            'n' => out.push('N'),
            'p' => {
                if next == Some('h') {
                    out.push('F');
                    i += 1;
                } else {
                    out.push('P');
                }
            }
            'q' => out.push('K'),
            'r' => out.push('R'),
            's' => {
                if next == Some('h') {
                    out.push('X');
                    i += 1;
                } else {
                    out.push('S');
                }
            }
            't' => {
                if next == Some('h') {
                    out.push('0');
                    i += 1;
                } else {
                    out.push('T');
                }
            }
            'w' => {
                if next == Some('h') {
                    out.push('W');
                    i += 1;
                } else if matches!(next, Some('a' | 'e' | 'i' | 'o' | 'u')) {
                    out.push('W');
                }
            }
            'x' => out.push_str("KS"),
            'z' => out.push('S'),
            _ => {}
        }
        i += 1;
    }
    out
}

/// Ultra-fast (<1ms) statistical n-gram + phonetic homophone disambiguator.
/// Supports loading an optional ARPA 3-gram model (`KENLM_ARPA` / `~/.mac-agent/en_3gram.arpa`)
/// and includes a built-in bigram/unigram table for zero-dependency offline disambiguation.
pub struct PhoneticLm {
    unigrams: HashMap<String, f32>,
    bigrams: HashMap<(String, String), f32>,
    homophones: HashMap<&'static str, &'static [&'static str]>,
}

impl Default for PhoneticLm {
    fn default() -> Self {
        Self::new()
    }
}

impl PhoneticLm {
    pub fn new() -> Self {
        let mut lm = Self {
            unigrams: HashMap::new(),
            bigrams: HashMap::new(),
            homophones: HashMap::new(),
        };
        lm.seed_builtin_stats();
        lm.seed_homophones();

        if let Some(path) = Self::find_arpa_path() {
            let _ = lm.load_arpa(&path);
        }
        lm
    }

    fn find_arpa_path() -> Option<std::path::PathBuf> {
        if let Ok(p) = std::env::var("KENLM_ARPA") {
            let pb = std::path::PathBuf::from(p);
            if pb.exists() {
                return Some(pb);
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let pb = Path::new(&home).join(".mac-agent").join("en_3gram.arpa");
            if pb.exists() {
                return Some(pb);
            }
        }
        None
    }

    fn seed_homophones(&mut self) {
        let groups: &[&[&str]] = &[
            &["right", "write"],
            &["high", "hi"],
            &["there", "their"],
            &["to", "too", "two"],
            &["for", "four"],
            &["by", "buy"],
            &["hear", "here"],
            &["see", "sea"],
            &["mail", "male"],
            &["sent", "cent"],
            &["new", "knew"],
            &["no", "know"],
            &["one", "won"],
            &["our", "hour"],
            &["wait", "weight"],
            &["where", "wear"],
            &["which", "witch"],
            &["than", "then"],
            &["your", "you're"],
            &["ad", "add"],
            &["site", "cite"],
        ];
        for g in groups {
            for &w in *g {
                self.homophones.insert(w, *g);
            }
        }
    }

    fn seed_builtin_stats(&mut self) {
        // Log-probability priors tuned for English + voice computer-use commands
        let uni = [
            ("write", -2.1),
            ("right", -2.5),
            ("hi", -2.3),
            ("high", -2.7),
            ("hello", -2.2),
            ("there", -2.0),
            ("their", -2.2),
            ("to", -1.2),
            ("too", -2.6),
            ("two", -2.5),
            ("here", -2.0),
            ("hear", -2.7),
            ("mail", -2.3),
            ("male", -3.1),
            ("new", -1.9),
            ("knew", -2.8),
            ("site", -2.4),
            ("cite", -3.4),
            ("click", -2.0),
            ("open", -1.9),
            ("send", -2.1),
            ("sent", -2.5),
        ];
        for (w, s) in uni {
            self.unigrams.insert(w.to_string(), s);
        }

        let bi = [
            // "write ..." vs "right ..."
            (("write", "hello"), -0.8),
            (("write", "hi"), -0.9),
            (("write", "a"), -1.0),
            (("write", "an"), -1.1),
            (("write", "the"), -1.2),
            (("write", "this"), -1.1),
            (("write", "that"), -1.1),
            (("write", "message"), -1.2),
            (("write", "email"), -1.2),
            (("write", "in"), -1.3),
            (("write", "to"), -1.3),
            (("right", "arrow"), -0.6),
            (("right", "click"), -0.5),
            (("right", "now"), -0.7),
            (("right", "side"), -0.8),
            (("right", "half"), -0.9),
            (("right", "there"), -0.9),
            (("right", "here"), -0.9),
            (("turn", "right"), -0.7),
            (("go", "right"), -0.9),
            (("on", "right"), -1.2),
            // "hi" vs "high"
            (("write", "hi"), -0.9),
            (("say", "hi"), -0.8),
            (("hi", "i'm"), -0.8),
            (("hi", "there"), -0.8),
            (("high", "school"), -0.9),
            (("high", "speed"), -1.0),
            // "there" vs "their"
            (("hi", "there"), -0.8),
            (("hello", "there"), -0.8),
            (("over", "there"), -0.8),
            (("in", "their"), -0.9),
            (("on", "their"), -0.9),
            // "here" vs "hear"
            (("click", "here"), -0.7),
            (("type", "here"), -0.7),
            (("write", "here"), -0.8),
            // "mail" vs "male"
            (("send", "mail"), -0.8),
            (("open", "mail"), -0.7),
            (("new", "mail"), -0.9),
        ];
        for ((a, b), s) in bi {
            self.bigrams.insert((a.to_string(), b.to_string()), s);
        }
    }

    pub fn load_arpa(&mut self, path: &Path) -> std::io::Result<()> {
        let raw = std::fs::read_to_string(path)?;
        let mut section = 0u8;
        for line in raw.lines() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            if t == "\\1-grams:" {
                section = 1;
                continue;
            } else if t == "\\2-grams:" {
                section = 2;
                continue;
            } else if t.starts_with('\\') {
                section = 0;
                continue;
            }
            let parts: Vec<&str> = t.split('\t').collect();
            if parts.len() < 2 {
                continue;
            }
            let Ok(prob) = parts[0].parse::<f32>() else {
                continue;
            };
            if section == 1 {
                self.unigrams.insert(parts[1].to_lowercase(), prob);
            } else if section == 2 {
                let words: Vec<&str> = parts[1].split_whitespace().collect();
                if words.len() == 2 {
                    self.bigrams
                        .insert((words[0].to_lowercase(), words[1].to_lowercase()), prob);
                }
            }
        }
        Ok(())
    }

    pub fn score_tokens(&self, tokens: &[String]) -> f32 {
        if tokens.is_empty() {
            return f32::NEG_INFINITY;
        }
        let mut score = 0.0f32;
        for (i, tok) in tokens.iter().enumerate() {
            let w = tok
                .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
                .to_lowercase();
            let uni = self.unigrams.get(&w).copied().unwrap_or(-4.5);
            if i > 0 {
                let prev = tokens[i - 1]
                    .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
                    .to_lowercase();
                if let Some(&bi) = self.bigrams.get(&(prev, w.clone())) {
                    score += bi;
                    continue;
                }
            }
            score += uni;
        }
        score
    }

    /// Disambiguates phonetic homophones (e.g. "right hello" -> "write hello", "write high" -> "write hi")
    /// and matches misheard tokens against live UI screen words with the same phonetic key.
    pub fn disambiguate(&self, text: &str, screen_words: &[String]) -> String {
        const CORE_COMMAND_VERBS: &[&str] = &[
            "open", "launch", "go", "visit", "switch", "focus", "close", "click", "press", "tap",
            "type", "write", "enter", "hit", "scroll", "drag", "draw", "move", "tile", "snap",
            "select", "choose", "create", "post", "delete", "search", "find", "read", "copy",
            "paste", "undo", "redo", "save", "refresh", "reload", "stop", "cancel", "abort",
            "pause", "wait", "send", "tab", "hello", "hi", "hey",
        ];

        let orig_tokens: Vec<String> = text.split_whitespace().map(str::to_string).collect();
        if orig_tokens.is_empty() {
            return text.trim().to_string();
        }

        // Index screen words by phonetic key for zero-hardcoding user/UI adaptation
        let mut screen_by_phonetic: HashMap<String, Vec<&str>> = HashMap::new();
        for sw in screen_words {
            for part in sw.split(|c: char| !c.is_alphanumeric()) {
                if part.len() >= 3 {
                    let pk = phonetic_key(part);
                    if !pk.is_empty() {
                        screen_by_phonetic.entry(pk).or_default().push(part);
                    }
                }
            }
        }

        let mut best_tokens = orig_tokens.clone();
        let mut best_score = self.score_tokens(&best_tokens);

        for idx in 0..orig_tokens.len() {
            let raw = &orig_tokens[idx];
            let clean = raw
                .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
                .to_lowercase();
            let trailing_punct: String = raw
                .chars()
                .rev()
                .take_while(|c| !c.is_alphanumeric())
                .collect::<String>()
                .chars()
                .rev()
                .collect();

            // Resolve common speech-recognition homophones from command context before
            // consulting optional language-model scores (which can vary by local ARPA file).
            let next_clean = orig_tokens
                .get(idx + 1)
                .map(|token| {
                    token
                        .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
                        .to_lowercase()
                })
                .unwrap_or_default();
            if clean == "right"
                && matches!(
                    next_clean.as_str(),
                    "hello"
                        | "high"
                        | "hi"
                        | "a"
                        | "an"
                        | "the"
                        | "this"
                        | "that"
                        | "message"
                        | "email"
                        | "text"
                        | "post"
                        | "in"
                        | "to"
                        | "something"
                )
            {
                let corrected = preserve_leading_case(raw, "write");
                best_tokens[idx] = format!("{corrected}{trailing_punct}");
                best_score = self.score_tokens(&best_tokens);
                continue;
            }

            if clean == "high" && idx > 0 {
                let previous = best_tokens[idx - 1]
                    .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
                    .to_lowercase();
                if previous == "write" {
                    let corrected = preserve_leading_case(raw, "hi");
                    best_tokens[idx] = format!("{corrected}{trailing_punct}");
                    best_score = self.score_tokens(&best_tokens);
                    continue;
                }
            }

            let is_known_verb = CORE_COMMAND_VERBS.contains(&clean.as_str());

            // 0. Snap near-phonetic ASR typos of leading command verbs (e.g. "Tybe" -> "Type")
            let pk = phonetic_key(&clean);
            if idx <= 1 && !is_known_verb && clean.len() >= 3 && !pk.is_empty() {
                if let Some(&verb) = CORE_COMMAND_VERBS
                    .iter()
                    .find(|&&v| phonetic_key(v) == pk && levenshtein_ascii(&clean, v) <= 1)
                {
                    let formatted = preserve_leading_case(raw, verb);
                    best_tokens[idx] = format!("{formatted}{trailing_punct}");
                    best_score = self.score_tokens(&best_tokens);
                    continue;
                }
            }

            // 1. Check live screen-word phonetic match (e.g. "Romani" -> "Romany"),
            // but never overwrite known command verbs (e.g. "Type" -> "Tab")
            // and require close edit distance so unrelated words don't collide.
            if !is_known_verb && pk.len() >= 3 {
                if let Some(matches) = screen_by_phonetic.get(&pk) {
                    let max_dist = if clean.len() <= 4 {
                        1
                    } else {
                        (clean.len() / 3).max(2)
                    };
                    for &m in matches {
                        let m_lower = m.to_lowercase();
                        if m_lower != clean && levenshtein_ascii(&clean, &m_lower) <= max_dist {
                            best_tokens[idx] = format!("{m}{trailing_punct}");
                            best_score = self.score_tokens(&best_tokens);
                            break;
                        }
                    }
                }
            }

            // 2. Check homophone group and score with n-gram LM
            if let Some(&group) = self.homophones.get(clean.as_str()) {
                for &cand in group {
                    if cand == clean {
                        continue;
                    }
                    let mut trial = best_tokens.clone();
                    let formatted = if raw
                        .chars()
                        .next()
                        .map(|c| c.is_uppercase())
                        .unwrap_or(false)
                    {
                        let mut ch = cand.chars();
                        match ch.next() {
                            Some(first) => first.to_uppercase().collect::<String>() + ch.as_str(),
                            None => cand.to_string(),
                        }
                    } else {
                        cand.to_string()
                    };
                    trial[idx] = format!("{formatted}{trailing_punct}");
                    let s = self.score_tokens(&trial);
                    if s > best_score + 0.05 {
                        best_score = s;
                        best_tokens = trial;
                    }
                }
            }
        }

        best_tokens.join(" ")
    }
}

fn preserve_leading_case(raw: &str, replacement: &str) -> String {
    if raw
        .chars()
        .next()
        .map(|c| c.is_uppercase())
        .unwrap_or(false)
    {
        let mut ch = replacement.chars();
        match ch.next() {
            Some(first) => first.to_uppercase().collect::<String>() + ch.as_str(),
            None => replacement.to_string(),
        }
    } else {
        replacement.to_string()
    }
}

pub(crate) fn levenshtein_ascii(a: &str, b: &str) -> usize {
    let a = a.as_bytes();
    let b = b.as_bytes();
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

#[cfg(test)]
mod tests {
    use super::PhoneticLm;

    #[test]
    fn never_rewrites_type_to_tab_from_screen_words() {
        let lm = PhoneticLm::new();
        let screen = vec![
            "New Tab".to_string(),
            "Tab Overview".to_string(),
            "Tab Group picker".to_string(),
        ];
        assert_eq!(
            lm.disambiguate("Type hello guys, that's AI.", &screen),
            "Type hello guys, that's AI."
        );
    }

    #[test]
    fn corrects_tybe_to_type_and_screen_proper_nouns() {
        let lm = PhoneticLm::new();
        assert_eq!(
            lm.disambiguate("Tybe, tybe, hello guys.", &[]),
            "Type, type, hello guys."
        );
        let screen = vec!["Romany".to_string()];
        assert_eq!(lm.disambiguate("Click Romani", &screen), "Click Romany");
    }
}
