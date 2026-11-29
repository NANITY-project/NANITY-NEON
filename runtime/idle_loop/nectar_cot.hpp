#pragma once
// =============================================================================
// nectar_cot.hpp — pure helpers for the standby CoT cycle (--idle-cot).
//
// The model writes its own next step in a <next> line after every answer. These
// helpers turn that line into a decision WITHOUT any predefined follow-up text:
//   * clean_note       — strip tags/newlines from the model's raw line
//   * classify_next    — did the model decide to talk to the user?
//   * note_is_usable   — long enough, and not a near-copy of a recent note
//   * pick_opener      — random sentence starter that steers the model's
//                        <next> line toward variety (the model writes the rest)
// Kept model-free so they can be unit tested (test_nectar_splice.cpp).
// =============================================================================
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <deque>
#include <vector>
#include <set>
#include <sstream>
#include <string>

namespace cotx {

inline std::string lower(std::string s) {
    for (auto& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

// Raw <next> text -> one clean line: cut at a closing tag, newlines -> spaces,
// collapse runs of spaces, trim, cap length.
inline std::string clean_note(std::string raw, size_t max_len = 200) {
    for (const char* tag : {"</next>", "</answer>", "<think>", "<answer>", "<next>"}) {
        size_t p = raw.find(tag);
        if (p != std::string::npos) raw.resize(p);
    }
    // The runtime appends brevity instructions to self-notes; the model copies them into its own
    // next-step line. They are instructions to the answerer, never part of the plan: cut them off.
    for (const char* ins : {"Ask in one short", "Answer in one short", "Comment on it briefly"}) {
        size_t p = raw.find(ins);
        if (p != std::string::npos) raw.resize(p);
    }
    std::string out;
    bool sp = true;
    for (char c : raw) {
        if (c == '\n' || c == '\r' || c == '\t') c = ' ';
        if (c == ' ') { if (sp) continue; sp = true; } else sp = false;
        out += c;
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    if (out.size() > max_len) out.resize(max_len);
    return out;
}

enum class NextKind { Normal, Ask, Correct };

// Did the model's own next-step line decide to address the user?
inline NextKind classify_next(const std::string& note) {
    const std::string n = lower(note);
    auto has = [&](const char* w) { return n.find(w) != std::string::npos; };
    // The model itself says it got something wrong or left something important out: a correction.
    // This is the one case where it may speak up about a topic it already covered.
    for (const char* c : {"forgot", "i missed", "left out", "made a mistake", "was wrong", "my mistake",
                          "correction", "correct my", "correct what i", "correct myself"})
        if (has(c)) return NextKind::Correct;
    if (has("ask") && (has("user") || has("them") || has(" you"))) return NextKind::Ask;
    if (has("check in") || has("day going") || has("how is the user") || has("how's the user")) return NextKind::Ask;
    if (has("check if the user") || has("check whether the user") ||
        has("see if the user") || has("see whether the user") || has("talk to the user")) return NextKind::Ask;
    return NextKind::Normal;
}

inline std::set<std::string> words_of(const std::string& s) {
    std::set<std::string> w;
    std::string cur;
    for (char c : lower(s)) {
        if (std::isalpha((unsigned char)c)) cur += c;
        else { if (cur.size() > 2) w.insert(cur); cur.clear(); }
    }
    if (cur.size() > 2) w.insert(cur);
    return w;
}

// Jaccard overlap of the word sets (words of 3+ letters), 0..1.
inline double word_overlap(const std::string& a, const std::string& b) {
    auto A = words_of(a), B = words_of(b);
    if (A.empty() || B.empty()) return 0.0;
    size_t inter = 0;
    for (const auto& w : A) if (B.count(w)) ++inter;
    return (double)inter / (double)(A.size() + B.size() - inter);
}

// Content words of a line: lowercase alphabetic words (2+ letters) minus function words and the
// generic task verbs ("explain", "think", ...), so two lines are compared by what they are ABOUT.
inline std::set<std::string> content_words(const std::string& s) {
    static const std::set<std::string> stop = {
        "the","and","for","are","was","were","can","how","why","what","when","who","which","that","this","these","those","with",
        "from","about","into","over","also","some","them","then","than","like","very","just","make","makes","each","other","such",
        "does","doing","your","yours","mine","they","their","there","here","have","has","had","been","will","would","could","should",
        "its","not","but","you","she","him","her","our","out","any","all","one","two","way","ways","more","most","much","many",
        "explain","describe","think","thinking","consider","provide","give","tell","discuss","break","down","ask","check","review",
        "list","mention","user","answer","question","short","brief","briefly","key","basic","simple","simply","focus","include","plan","task"};
    std::set<std::string> w;
    std::string cur;
    auto flush = [&]() { if (cur.size() >= 2 && !stop.count(cur)) w.insert(cur); cur.clear(); };
    for (char c : lower(s)) {
        if (std::isalpha((unsigned char)c)) cur += c; else flush();
    }
    flush();
    return w;
}

// How much `a` and `b` are about the same thing: shared content words / the smaller set.
// Zero unless at least two content words are shared, so one common word ("AI") is not a repeat.
inline double topic_overlap(const std::string& a, const std::string& b) {
    const auto A = content_words(a), B = content_words(b);
    if (A.empty() || B.empty()) return 0.0;
    size_t shared = 0;
    for (const auto& w : A) if (B.count(w)) ++shared;
    if (shared < 2) return 0.0;
    return (double)shared / (double)std::min(A.size(), B.size());
}

// Has the speaker already covered this? (Used so it explains a thing once, like a person.)
inline bool repeats_topic(const std::string& text, const std::vector<std::string>& covered, double thr = 0.6) {
    for (const auto& c : covered) if (topic_overlap(text, c) >= thr) return true;
    return false;
}

// Usable = at least 4 words and not a near-copy (>= 0.7 overlap) of a recent note.
inline bool note_is_usable(const std::string& note, const std::deque<std::string>& recent) {
    std::istringstream is(note);
    std::string w;
    int n = 0;
    while (is >> w) ++n;
    if (n < 4) return false;
    for (const auto& r : recent) if (word_overlap(note, r) >= 0.7) return false;
    return true;
}

enum class OpenerMode { General, AfterUser, Waiting };

// Random sentence starters. The model completes the line itself; the starter
// only biases it toward different kinds of next step each time.
//   AfterUser : it just served the user, so lean toward checking in with them
//   Waiting   : it asked the user something and no reply has come yet, so the
//               next step must be its OWN thinking, not more talk at the user
inline std::string pick_opener(unsigned r, OpenerMode mode) {
    static const char* general[] = {
        "I wonder whether", "It might help to", "Maybe I should", "Next, I could",
        "I'm curious about", "One thing I haven't double-checked is", "Perhaps I should look at",
        "It would be useful to", "Something I could explore is", "I could try to",
        "Something important I may have left out is",
    };
    static const char* user_ward[] = {
        "Maybe I should ask the user whether", "I could check if the user wants",
        "It might help to ask the user if", "I should see whether the user needs",
    };
    static const char* waiting[] = {
        "While I wait, I could think about", "While I wait, I wonder whether",
        "Meanwhile, I could double-check whether", "While waiting, it might help to review",
        "In the meantime, I'm curious about",
    };
    switch (mode) {
        case OpenerMode::AfterUser: return user_ward[r % (sizeof(user_ward) / sizeof(user_ward[0]))];
        case OpenerMode::Waiting:   return waiting[r % (sizeof(waiting) / sizeof(waiting[0]))];
        default:                    return general[r % (sizeof(general) / sizeof(general[0]))];
    }
}

// -----------------------------------------------------------------------------
// Vocabulary classes used to keep the tag structure intact. The runtime INJECTS
// every opening tag (<think>, <answer>, <next>); the model only ever needs to
// produce closing tags. So opening-tag tokens are banned outright, and after a
// bare "<" only a "/" may follow, after "</" only the current block's own word.
// (Token strings are byte-level BPE: a leading space is the two bytes 0xC4 0xA0.)
// -----------------------------------------------------------------------------
struct TagVocab {
    std::vector<int32_t> lt;        // any token whose text starts with '<'
    std::vector<int32_t> lt_open;   // starts with '<' but is not "<" or "</...", plus every " <"-prefixed token
    std::vector<int32_t> nl;        // contains a newline
    std::vector<int32_t> slash;     // starts with '/' (no leading space)
    std::vector<int32_t> close_word[3];   // "think", "answer", "next"
};

inline TagVocab build_tag_vocab(const std::vector<std::string>& tokens, size_t n_vocab) {
    TagVocab v;
    for (size_t i = 0; i < tokens.size() && i < n_vocab; ++i) {
        const std::string& t = tokens[i];
        const bool sp = t.size() >= 2 && (unsigned char)t[0] == 0xC4 && (unsigned char)t[1] == 0xA0;
        const std::string body = t.substr(sp ? 2 : 0);
        const int32_t id = (int32_t)i;
        if (!body.empty() && body[0] == '<') {
            v.lt.push_back(id);
            if (sp || (body != "<" && body.compare(0, 2, "</") != 0)) v.lt_open.push_back(id);
        }
        if (t.find("\xC4\x8A") != std::string::npos) v.nl.push_back(id);
        if (!sp && !body.empty() && body[0] == '/') v.slash.push_back(id);
        if (!sp && body == "think")  v.close_word[0].push_back(id);
        if (!sp && body == "answer") v.close_word[1].push_back(id);
        if (!sp && body == "next")   v.close_word[2].push_back(id);
    }
    return v;
}

// -----------------------------------------------------------------------------
// The "Reply:" decision. At the end of every think block the model picks yes
// (speak now) or no (stay in thought, skip the answer). The runtime restricts
// that one token to these ids, so the choice is always a clean yes or no and
// the model is simply free to pick either.
// -----------------------------------------------------------------------------
struct ChoiceVocab {
    std::vector<int32_t> yes, no;
};

inline ChoiceVocab build_choice_vocab(const std::vector<std::string>& tokens, size_t n_vocab) {
    ChoiceVocab v;
    for (size_t i = 0; i < tokens.size() && i < n_vocab; ++i) {
        const std::string& t = tokens[i];
        const bool sp = t.size() >= 2 && (unsigned char)t[0] == 0xC4 && (unsigned char)t[1] == 0xA0;
        const std::string body = lower(t.substr(sp ? 2 : 0));
        if (body == "yes") v.yes.push_back((int32_t)i);
        else if (body == "no") v.no.push_back((int32_t)i);
    }
    return v;
}

// Did the chosen token say yes? (" yes", "Yes", "YES" -> true; " no", "No" -> false)
inline bool says_yes(const std::string& piece) {
    return lower(piece).find('y') != std::string::npos;
}

// -----------------------------------------------------------------------------
// ChatML seed: [<|im_start|>] system <text> <|im_end|> / user <first message> / assistant (open).
// `bos_is_im_start` = the tokenizer's BOS id already IS <|im_start|> (encode(add_bos=true) prepends
// it), so the sequence must not start with two. Pure, so it can be unit tested.
// -----------------------------------------------------------------------------
inline std::string compose_seed(bool bos_is_im_start, const std::string& system_text, const std::string& first_user) {
    std::string s = bos_is_im_start ? "" : "<|im_start|>";
    s += "system\n" + system_text;
    if (system_text.empty() || system_text.back() != '\n') s += "\n";
    s += "<|im_end|>\n<|im_start|>user\n" + first_user + "<|im_end|>\n<|im_start|>assistant\n";
    return s;
}

} // namespace cotx