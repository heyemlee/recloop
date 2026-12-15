/**
 * HTML character references in catalog text. Item titles come straight from the dataset's
 * metadata, and some still carry them ("eBerry&reg; Leather Notebook", "8.5&rdquo; x 11&rdquo;").
 * The data stays as ingested (it feeds the text embeddings, text recall and the offline
 * reports); the pages decode it for display.
 */

// HTML 4's named references (its Latin-1, symbol and special sets) and &apos;, at the code
// points browsers use today (&lang; and &rang; are U+27E8 and U+27E9). A name followed by :hex
// has that code point; a name without one has the previous name's code point + 1.
const TABLE = `
  quot:22 amp:26 apos lt:3c gt:3e
  nbsp:a0 iexcl cent pound curren yen brvbar sect uml copy ordf laquo not shy reg macr deg plusmn
  sup2 sup3 acute micro para middot cedil sup1 ordm raquo frac14 frac12 frac34 iquest Agrave Aacute
  Acirc Atilde Auml Aring AElig Ccedil Egrave Eacute Ecirc Euml Igrave Iacute Icirc Iuml ETH Ntilde
  Ograve Oacute Ocirc Otilde Ouml times Oslash Ugrave Uacute Ucirc Uuml Yacute THORN szlig agrave
  aacute acirc atilde auml aring aelig ccedil egrave eacute ecirc euml igrave iacute icirc iuml eth
  ntilde ograve oacute ocirc otilde ouml divide oslash ugrave uacute ucirc uuml yacute thorn yuml
  OElig:152 oelig Scaron:160 scaron Yuml:178 fnof:192 circ:2c6 tilde:2dc
  Alpha:391 Beta Gamma Delta Epsilon Zeta Eta Theta Iota Kappa Lambda Mu Nu Xi Omicron Pi Rho
  Sigma:3a3 Tau Upsilon Phi Chi Psi Omega
  alpha:3b1 beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho
  sigmaf sigma tau upsilon phi chi psi omega thetasym:3d1 upsih piv:3d6
  ensp:2002 emsp thinsp:2009 zwnj:200c zwj lrm rlm ndash:2013 mdash lsquo:2018 rsquo sbquo
  ldquo:201c rdquo bdquo dagger:2020 Dagger bull hellip:2026 permil:2030 prime:2032 Prime
  lsaquo:2039 rsaquo oline:203e frasl:2044 euro:20ac
  image:2111 weierp:2118 real:211c trade:2122 alefsym:2135
  larr:2190 uarr rarr darr harr crarr:21b5 lArr:21d0 uArr rArr dArr hArr
  forall:2200 part:2202 exist empty:2205 nabla:2207 isin notin ni:220b prod:220f sum:2211 minus
  lowast:2217 radic:221a prop:221d infin ang:2220 and:2227 or cap cup int there4:2234 sim:223c
  cong:2245 asymp:2248 ne:2260 equiv le:2264 ge sub:2282 sup nsub sube:2286 supe oplus:2295
  otimes:2297 perp:22a5 sdot:22c5 lceil:2308 rceil lfloor rfloor loz:25ca
  spades:2660 clubs:2663 hearts:2665 diams lang:27e8 rang
`;

const NAMED = new Map<string, string>();
let code = 0;
for (const entry of TABLE.trim().split(/\s+/)) {
  const [name, hex] = entry.split(":");
  code = hex === undefined ? code + 1 : parseInt(hex, 16);
  NAMED.set(name, String.fromCodePoint(code));
}

// &#128; to &#159; are read as Windows-1252, as browsers do (0x81, 0x8d, 0x8f, 0x90 and 0x9d
// have no character there and stay as they are).
const WINDOWS_1252 = [
  0x20ac, 0x81, 0x201a, 0x192, 0x201e, 0x2026, 0x2020, 0x2021, 0x2c6, 0x2030, 0x160, 0x2039, 0x152, 0x8d, 0x17d, 0x8f,
  0x90, 0x2018, 0x2019, 0x201c, 0x201d, 0x2022, 0x2013, 0x2014, 0x2dc, 0x2122, 0x161, 0x203a, 0x153, 0x9d, 0x17e, 0x178,
];

function numeric(n: number): string {
  if (n >= 0x80 && n <= 0x9f) return String.fromCodePoint(WINDOWS_1252[n - 0x80]);
  if (n === 0 || n > 0x10ffff || (n >= 0xd800 && n <= 0xdfff)) return "\ufffd";
  return String.fromCodePoint(n);
}

const REFERENCE = /&(?:#(\d+)|#[xX]([\da-fA-F]+)|([A-Za-z][A-Za-z\d]*));/g;

/**
 * The text with its character references decoded: named ones (&reg;, &amp;, &rdquo; ...) and
 * numeric ones (&#39;, &#x2019;). A reference must end with ";", so a bare "&" ("Work & Office",
 * "Life&Success") and unknown names stay as written. A non-breaking space becomes a plain one:
 * in listing titles it is left over from the seller's HTML, and words joined by it cannot wrap.
 */
export function decodeEntities(text: string): string {
  if (!text.includes("&")) return text;
  return text.replace(REFERENCE, (reference, decimal?: string, hex?: string, name?: string) => {
    let ch: string | undefined;
    if (name !== undefined) ch = NAMED.get(name);
    else ch = numeric(decimal !== undefined ? parseInt(decimal, 10) : parseInt(hex!, 16));
    if (ch === undefined) return reference;
    return ch === "\u00a0" ? " " : ch;
  });
}
