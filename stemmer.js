// A compact JavaScript implementation of the classic Porter stemming
// algorithm (Porter, 1980 -- the algorithm itself is public domain).
// It won't match nltk's PorterStemmer output in every edge case, but it
// captures the common suffix-stripping rules (-ing, -ed, -s, -tion, etc.)
// that matter for spam/ham word matching.

function isVowel(ch) {
  return "aeiou".indexOf(ch) !== -1;
}

function measure(stem) {
  // counts VC repetitions (consonant-vowel groups) in the stem
  let m = 0;
  let i = 0;
  const n = stem.length;
  while (i < n) {
    while (i < n && !isVowel(stem[i])) i++;
    while (i < n && isVowel(stem[i])) i++;
    if (i <= n) m++;
  }
  return m > 0 ? m - 1 : 0;
}

function endsWith(word, suffix) {
  return word.endsWith(suffix);
}

function replaceEnd(word, suffix, replacement) {
  return word.slice(0, word.length - suffix.length) + replacement;
}

function containsVowel(stem) {
  for (const ch of stem) if (isVowel(ch)) return true;
  return false;
}

function porterStem(word) {
  word = word.toLowerCase();
  if (word.length <= 2) return word;

  // Step 1a
  if (endsWith(word, "sses")) word = replaceEnd(word, "sses", "ss");
  else if (endsWith(word, "ies")) word = replaceEnd(word, "ies", "i");
  else if (endsWith(word, "ss")) {
    // keep as-is
  } else if (endsWith(word, "s")) word = word.slice(0, -1);

  // Step 1b
  let step1bFlag = false;
  if (endsWith(word, "eed")) {
    const stem = word.slice(0, -3);
    if (measure(stem) > 0) word = stem + "ee";
  } else if (endsWith(word, "ed") && containsVowel(word.slice(0, -2))) {
    word = word.slice(0, -2);
    step1bFlag = true;
  } else if (endsWith(word, "ing") && containsVowel(word.slice(0, -3))) {
    word = word.slice(0, -3);
    step1bFlag = true;
  }

  if (step1bFlag) {
    if (endsWith(word, "at") || endsWith(word, "bl") || endsWith(word, "iz")) {
      word += "e";
    } else if (
      word.length >= 2 &&
      word[word.length - 1] === word[word.length - 2] &&
      !"lsz".includes(word[word.length - 1])
    ) {
      word = word.slice(0, -1);
    } else if (measure(word) === 1 && word.length >= 3) {
      const c1 = word[word.length - 3];
      const v = word[word.length - 2];
      const c2 = word[word.length - 1];
      if (
        !isVowel(c1) &&
        isVowel(v) &&
        !isVowel(c2) &&
        !"wxy".includes(c2)
      ) {
        word += "e";
      }
    }
  }

  // Step 1c
  if (endsWith(word, "y") && containsVowel(word.slice(0, -1))) {
    word = word.slice(0, -1) + "i";
  }

  // Step 2 (common suffixes)
  const step2 = [
    ["ational", "ate"], ["tional", "tion"], ["enci", "ence"], ["anci", "ance"],
    ["izer", "ize"], ["abli", "able"], ["alli", "al"], ["entli", "ent"],
    ["eli", "e"], ["ousli", "ous"], ["ization", "ize"], ["ation", "ate"],
    ["ator", "ate"], ["alism", "al"], ["iveness", "ive"], ["fulness", "ful"],
    ["ousness", "ous"], ["aliti", "al"], ["iviti", "ive"], ["biliti", "ble"],
  ];
  for (const [suf, rep] of step2) {
    if (endsWith(word, suf)) {
      const stem = word.slice(0, -suf.length);
      if (measure(stem) > 0) word = stem + rep;
      break;
    }
  }

  // Step 3
  const step3 = [
    ["icate", "ic"], ["ative", ""], ["alize", "al"], ["iciti", "ic"],
    ["ical", "ic"], ["ful", ""], ["ness", ""],
  ];
  for (const [suf, rep] of step3) {
    if (endsWith(word, suf)) {
      const stem = word.slice(0, -suf.length);
      if (measure(stem) > 0) word = stem + rep;
      break;
    }
  }

  // Step 4
  const step4 = [
    "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement",
    "ment", "ent", "ou", "ism", "ate", "iti", "ous", "ive", "ize",
  ];
  for (const suf of step4) {
    if (endsWith(word, suf)) {
      const stem = word.slice(0, -suf.length);
      if (measure(stem) > 1) {
        if (suf === "ion") {
          if (stem.endsWith("s") || stem.endsWith("t")) word = stem;
        } else {
          word = stem;
        }
      }
      break;
    }
  }
  if (endsWith(word, "ion")) {
    const stem = word.slice(0, -3);
    if (measure(stem) > 1 && (stem.endsWith("s") || stem.endsWith("t"))) {
      word = stem;
    }
  }

  // Step 5a
  if (endsWith(word, "e")) {
    const stem = word.slice(0, -1);
    if (measure(stem) > 1) word = stem;
    else if (measure(stem) === 1) {
      const c1 = stem[stem.length - 2];
      const v = stem[stem.length - 1];
      const cvc = stem.length >= 2 && !isVowel(c1) && isVowel(v);
      if (!cvc) word = stem;
    }
  }

  // Step 5b
  if (
    measure(word) > 1 &&
    word.length >= 2 &&
    word[word.length - 1] === "l" &&
    word[word.length - 2] === "l"
  ) {
    word = word.slice(0, -1);
  }

  return word;
}

// Standard English stopword list (same set nltk.corpus.stopwords ships with)
const STOPWORDS = new Set([
  "i","me","my","myself","we","our","ours","ourselves","you","you're","you've",
  "you'll","you'd","your","yours","yourself","yourselves","he","him","his",
  "himself","she","she's","her","hers","herself","it","it's","its","itself",
  "they","them","their","theirs","themselves","what","which","who","whom",
  "this","that","that'll","these","those","am","is","are","was","were","be",
  "been","being","have","has","had","having","do","does","did","doing","a",
  "an","the","and","but","if","or","because","as","until","while","of","at",
  "by","for","with","about","against","between","into","through","during",
  "before","after","above","below","to","from","up","down","in","out","on",
  "off","over","under","again","further","then","once","here","there","when",
  "where","why","how","all","any","both","each","few","more","most","other",
  "some","such","no","nor","not","only","own","same","so","than","too","very",
  "s","t","can","will","just","don","don't","should","should've","now","d",
  "ll","m","o","re","ve","y","ain","aren","aren't","couldn","couldn't",
  "didn","didn't","doesn","doesn't","hadn","hadn't","hasn","hasn't","haven",
  "haven't","isn","isn't","ma","mightn","mightn't","mustn","mustn't","needn",
  "needn't","shan","shan't","shouldn","shouldn't","wasn","wasn't","weren",
  "weren't","won","won't","wouldn","wouldn't",
]);
