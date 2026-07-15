# 20 Primary Sources: The Battle of the Somme (1916)

Real, freely accessible primary and near-primary sources spanning official
war records, official despatches, contemporary press accounts written by
embedded correspondents, and personal diaries/letters. Where I found a
direct permalink via search, it's given below. For archive-hosted personal
papers without a stable direct-document URL, I've given the exact
collection/search path — these archives don't allow automated fetching, so
open the link yourself and download the text/PDF, then save it into
`data/raw/` (see `_TEMPLATE.txt` for the metadata header format).

**Verify copyright status yourself before wide redistribution** — everything
below is either a pre-1923 U.S.-published work (clearly public domain in the
US), a Crown/official record, or an archive explicitly offering free
research access; a couple of personal-diary collections are access-free but
may carry archive-specific reuse terms.

## Official records & despatches

1. **Sir Douglas Haig's Despatch on the Somme Offensive** (23 Dec 1916) — full transcription, WWI Document Archive: https://wwi.lib.byu.edu/index.php/1916_Documents (see "1916 Documents" list)
2. **Diaries of Sir Douglas Haig, Commander-in-Chief, BEF** — digitized manuscript diaries, National Library of Scotland: https://www.nls.uk/collections/personal-and-family-history/first-world-war/diaries-of-sir-douglas-haig/
3. **UK National Archives — Battalion War Diaries, WO 95 series** — official unit war diaries transcribed by the crowdsourced Operation War Diary project: https://www.nationalarchives.gov.uk/ (search "WO 95 Somme war diaries")
4. **"Source Records of the Great War" (Vol. IV, 1916)** — compiled official documents, despatches, and communiqués: available via Internet Archive / Project Gutenberg (search title)
5. **Karl von Bülow, "Experience of the German 1st Army in the Somme Battle"** (US Army Engineer School translation, 1917) — German staff report on lessons from the Somme, listed in Dakota Wesleyan University's WWI primary source collection: https://library.dwu.edu/his382/scanned_documents

## Contemporary press/eyewitness accounts (embedded correspondents)

6. **John Buchan, "The Battle of the Somme, First Phase"** (1916) — Library of Congress, public domain: https://www.loc.gov/item/35025112/
7. **John Buchan, "The Battle of the Somme"** (1917, full account) — Library of Congress, public domain: https://www.loc.gov/item/17014221/
8. **Philip Gibbs, "The Battles of the Somme"** (1917) — official press correspondent's account, Library of Congress, public domain: https://www.loc.gov/item/17003464/

## Soldiers' diaries

9. **Charlie May, diary of a Manchester Pals officer** (killed 1 July 1916, first day of the Somme) — Imperial War Museum holding, digitized excerpts via British Online Archives "Life on the Front Line": https://britishonlinearchives.com/collections/35
10. **Rev. Ernest C. Crosse, chaplain's diary, 8th/9th Devonshire Regiment** — describes caring for the wounded during the Somme, Imperial War Museum / British Online Archives: https://britishonlinearchives.com/collections/35
11. **Herbert Arthur Stewart, "From Mons to Loos: Being the Diary of a Supply Officer"** (1916) — Dakota Wesleyan University WWI collection: https://library.dwu.edu/his382/scanned_documents
12. **N. Hersent, diary of a French civilian near the front (May–Aug 1916)** — translated diary covering the start of the Somme offensive, British Online Archives: https://britishonlinearchives.com/collections/35
13. **Officer diaries, Nov 1915–Nov 1916 (Somme sector: Beaumont Hamel, Fricourt, Ginchy, Flers-Courcelette)** — Imperial War Museum collection via British Online Archives: https://britishonlinearchives.com/collections/35/volumes/204
14. **Siegfried Sassoon's manuscript diaries** (wounded at the Somme, 1916) — Cambridge University Library digital collections (search "Sassoon diaries Cambridge")
15. **Private Edward Lynch, 45th Battalion AIF, personal account of the Somme** — Australian War Memorial / Museums Victoria: https://collections.museumsvictoria.com.au/articles/14946

## Soldiers' letters

16. **J.E. Hodder-Williams, "One Young Man"** (1917) — letters/account of a clerk who enlisted, was wounded at the Somme: Dakota Wesleyan University WWI collection: https://library.dwu.edu/his382/scanned_documents
17. **Europeana 1914–1918 collection** — crowdsourced family letters and diaries from WWI, searchable by "Somme": https://www.europeana.eu/en/collections/topic/226-world-war-i
18. **Australian War Memorial Private Records collection** — soldiers' letters home from the Somme sector, 1916: https://www.awm.gov.au/collection (search "Somme letters 1916")
19. **Canadian Letters and Images Project** — digitized Canadian soldiers' letters, including from the Somme (Courcelette, Ancre Heights): https://canadianletters.ca/

## Visual/annotated primary records

20. **Canadian War Museum, "Battle of the Somme Resources: Primary Source Materials"** — annotated wartime art, sketches, and eyewitness captions from the Somme sector: https://www.warmuseum.ca/firstworldwar/wp-content/mcme-uploads/2016/07/4-b-5-b-resources-primary-source-materials_e.pdf

---

## Ingestion workflow

1. Open each link, download/copy the full text (or OCR the PDF for scanned
   items — Library of Congress items have an "online text" version).
2. Save as `data/raw/<short-slug>.txt`, with the metadata header shown in
   `data/raw/_TEMPLATE.txt` (title, author, date, doc_type, source_url).
3. Run `python ingest.py` to rebuild the index.
