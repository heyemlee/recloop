/**
 * Category illustrations for the demo. Recommendation cards and assistant results
 * share titles, but only the item endpoint has a category path. Use the same title
 * rules everywhere and leave unknown products on their catalog photo. The rules read the
 * title as shown, its HTML entities decoded.
 */
import { decodeEntities } from "./entities";

type Product = { title: string; image_url?: string | null };

function illustration(title: string): string | undefined {
  const t = title.toLowerCase();

  // A handset can be a phone, a headset accessory or a stand.
  if (
    /\b(phone|telephone|telephones|handsets?|cordless answering system)\b/.test(t) &&
    /\b(corded|cordless|landline|dect|caller id|link2cell|handsets?)\b/.test(t) &&
    !/\b(adapter|stand|case|cover|headset|holder|service|battery|batteries|cable|lifter)\b/.test(t)
  ) {
    return /\b(accessory|extra) (cordless )?handset\b/.test(t) ? "fold" : "duo";
  }

  if (/\b(shredder|powershred)\b/.test(t)) {
    if (/\bsheets\b/.test(t) && /lubricant|sharpening/.test(t)) return "sheets";
    if (/\boil\b/.test(t)) return "oil";
    if (!/\bbags?\b/.test(t)) return "shredder";
  }
  if (/\blaminating (pouch|pouches|film|sheets)\b/.test(t)) return "laminating";
  if (/\blaminator\b/.test(t) && !/pouches|sleeves/.test(t)) return "laminator";
  if (/\bmonitor (stand|riser)\b/.test(t)) return "monitor-stand";
  if (/\blabel (printer|maker)\b/.test(t) && !/tape|rolls|labels|refill/.test(t)) return "label-printer";
  if (/\b(glue|adhesive) sticks?\b/.test(t)) return "glue";
  if (/\bcalendars?\b/.test(t) && !/planner|refill|checkbook|pins|calendar base/.test(t)) return "calendar";
  if (/\bpaper ?clips?\b/.test(t) && !/dispenser|holder/.test(t)) return "paper-clips";
  if (
    /\b(erasers?|rubber eraser)\b/.test(t) &&
    !/refill|caps?|markers?|dry erase|whiteboard|chalk|with eraser|pencils|sharpener/.test(t)
  )
    return "erasers";
  if (/\btoner\b/.test(t) && !/\bwith toner\b/.test(t)) return "toner";
  if (/\bink(jet)? cartridges?\b|\bink tank[s]?\b|\b(inkjet|ink) multi-?pack\b/.test(t)) {
    if (/fountain|calligraphy|rollerball|\bpen\b/.test(t)) return;
    if (/cyan/.test(t) && /magenta/.test(t) && /yellow/.test(t)) return "ink-cmy";
    return /\bblack\b/.test(t) && !/tri-?color|cyan|magenta|yellow/.test(t) ? "ink-black" : "ink-color";
  }
  if (/\b(labels|address label roll)\b/.test(t) && !/label maker|printer with/.test(t))
    return /\brolls?\b/.test(t) ? "label-rolls" : "labels";
  if (/\b(copy|printing|multipurpose|printer|photo|inkjet|laser) paper\b/.test(t)) return "paper";
  if (
    /\b(printer|all-in-one)\b/.test(t) &&
    !/cartridge|label|paper|ink refill|ribbon|drum|stand|cable|binder|postcards|sheets/.test(t)
  )
    return "printer";

  if (/\b(index|rotary file|flash) cards?\b/.test(t) && !/\b(holders?|storage|box)\b/.test(t)) return "index-cards";
  if (/\b(sticky|self-stick|adhesive|post-it|super sticky|pop-up) notes?\b/.test(t) && !/holder|dispenser/.test(t))
    return /canary|yellow/.test(t) && !/assorted/.test(t) ? "notes-yellow" : "notes";
  if (/\b(tape dispenser|desktop dispenser)s?\b/.test(t)) return "tape";
  if (/\b(packing|packaging|shipping|clear|transparent) tape\b/.test(t)) return "packing-tape";
  if (/\bstaplers?\b/.test(t) && !/stapler remover|staples for/.test(t)) return "stapler";
  if (/\bbinder clips?\b/.test(t)) return "clips";
  if (
    /\b(ring|view) binders?\b/.test(t) &&
    !/lifter|dividers|sleeves|inserts|protectors|punch|tabs|pocket pages|binder pockets|pouch/.test(t)
  )
    return /\b(white|ivory)\b/.test(t) ? "white-binder" : "binder";
  if (/\bfolders?\b/.test(t) && !/tabs for|folder tabs|labels|organizer/.test(t)) {
    return /hanging/.test(t) && !/smead/.test(t) ? "hanging-files" : "files";
  }
  if (/\b(envelopes|mailers)\b/.test(t) && !/opener|holder|cards with|greeting cards|thank you cards/.test(t))
    return "envelopes";
  if (/\bclipboards?\b/.test(t)) return "clipboard";
  if (/\bmouse ?pads?\b/.test(t)) return "mouse-pad";
  if (/\b(letter|document|paper|desk) trays?\b/.test(t)) return "trays";
  if (/\bdrawer organizers?\b/.test(t)) return "divider";
  if (/\b(pencil|pen) (holders?|cups?)\b/.test(t)) return "pen-cup";
  if (/\bdesk(top)?\b.*\b(organizer|sorter)s?\b/.test(t)) return "organizer";
  if (/\bcalculators?\b/.test(t) && !/case|cover|ribbon|paper|rolls?|scoring chart/.test(t))
    return /scientific|graphing/.test(t) ? "scientific" : "calculator";
  if (/\bself[- ]inking\b.*\bstamp\b/.test(t) && !/refill|replacement/.test(t)) return "stamp";
  if (/\b(notebooks?|planner|journal)\b/.test(t) && !/refill|inserts?|laptop|covers? (only|for)/.test(t)) {
    if (/spiral|wirebound|wire-bound/.test(t)) return "spiral";
    return /journal|hard ?cover|hardbound/.test(t) ? "journal" : "notebook";
  }

  if (/\bsharpeners?\b/.test(t) && /pencil/.test(t)) return "sharpener";
  const assorted = /assorted|multi-?colou?r|variety|rainbow/.test(t);
  if (/\bhighlighters?\b/.test(t)) return !assorted && /yellow/.test(t) ? "highlighters-yellow" : "highlighters";
  if (/\bmarkers?\b/.test(t) && !/board|eraser|holder|refill|paper|storage|page markers|tab markers/.test(t)) {
    if (/permanent|sharpie/.test(t)) {
      if (/king size|magnum|jumbo/.test(t)) return "permanent-wide";
      if (!assorted && /black/.test(t) && /\b(12|24|36|dozen)\b/.test(t)) return "permanent-pack";
      return "permanent";
    }
    if (!assorted && /black/.test(t)) return "markers-black";
    return /fine|fashion|bright/.test(t) ? "markers-fine" : "markers";
  }
  if (/\b(whiteboard|dry[- ]erase board)\b/.test(t) && !/cleaner|eraser|spray|marker set|magnets|tape/.test(t))
    return "whiteboard";
  if (
    /\bpencils?\b/.test(t) &&
    !/lead refill|pencil lead|refill|case|box|bag|pouch|caps|grip|holder|extender|drawer|moistener/.test(t)
  ) {
    if (/drafting/.test(t)) return "drafting";
    if (/mechanical/.test(t)) return "mechanical";
    return /color|colour|prisma/.test(t) ? "colored-pencils" : "pencils";
  }
  if (/\bink\b/.test(t) && /\b(bottle|bottled)\b/.test(t) && !/printer|refill kit/.test(t)) return "bottled-ink";
  if (
    /\b(pens?|ball ?point|roller ?ball|fineliners?)\b/.test(t) &&
    !/holder|case|cartridge|pouch|glue|correction|eraser|stylus|organizer|clip-on|presenter|pen loop|desk stand|pen users|clip for|sticker/.test(
      t,
    )
  ) {
    if (/\brefills?\b/.test(t) && !/with .*refill/.test(t)) return "refills";
    if (/fountain pen ink/.test(t)) return "bottled-ink";
    if (/fountain|calligraphy/.test(t)) return /gold|black/.test(t) ? "fountain-gold" : "fountain";
    if (/fineliner|fine liner|porous|micron|felt[- ]tip/.test(t))
      return assorted ? "felt-colors" : "fineliners";
    if (assorted || /pastel/.test(t)) return "pens-colors";
    if (/\bred\b/.test(t)) return "gel";
    if (/ball ?point/.test(t)) return /\bblue\b/.test(t) ? "ballpoint-blue" : "ballpoint";
    if (/\bblack\b/.test(t) && /gel/.test(t)) return "gel-black";
    return "pens";
  }
}

/** Only resolves a URL for rendering. Never write it to a product, trace or event. */
export function productPhoto(item: Product | null | undefined) {
  const name = item && illustration(decodeEntities(item.title));
  return name ? `/studio/${name}.webp` : item?.image_url || undefined;
}

/** One image per placement, keeping the feed's order and the earlier pages' first choices. */
export function distinctPhotoSources(pages: (Product | undefined)[][], exclude?: Product | null) {
  const used = new Set([productPhoto(exclude), exclude?.image_url]);
  const cards = pages.flatMap((page) => {
    const batch = page.map((item) => {
      const urls = new Set([productPhoto(item), item?.image_url]);
      const choices = [...urls].filter((url): url is string => !!url && !used.has(url));
      return { choices, sources: [] as string[] };
    });

    // A listing with no original photo gets first claim on its category illustration.
    for (const card of [...batch].sort((a, b) => a.choices.length - b.choices.length)) {
      const src = card.choices.find((url) => !used.has(url));
      if (src) {
        used.add(src);
        card.sources.push(src);
      }
    }
    return batch;
  });

  // A failed load must never fall back to another card's image.
  return cards.map(({ choices, sources }) => {
    const backup = choices.find((url) => !used.has(url));
    if (backup) {
      used.add(backup);
      sources.push(backup);
    }
    return sources;
  });
}
