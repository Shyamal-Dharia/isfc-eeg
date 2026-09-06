"""Build the two shareable result pages.

Kept in the repository rather than a scratch directory so the pages can be
regenerated after the statistics change, which they have several times.
"""

import argparse
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCR = Path("/tmp/claude-3147505/-project-rrg-cevacu-shyamal-isfc-eeg"
           "/0fc5db43-28c8-408c-a762-a4d7621cbf64/scratchpad")
WEB = SCR / "web2"
F = json.loads((SCR / "story_facts.json").read_text())
N = json.loads((SCR / "new_facts.json").read_text())
DS = ["SEED_VII", "SEED_V", "SEED_IV", "SEED", "SEED-france", "SEED-germany",
      "SEED_MYA"]
NICE = {d: d.replace("_", "-") for d in DS}
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]


def uri(name):
    return "data:image/jpeg;base64," + base64.b64encode(
        (WEB / f"{name}.jpg").read_bytes()).decode()


def count(measure, version="v3_iclabel"):
    return sum(1 for ds in F[measure][version]
               for p in F[measure][version][ds].values() if p < .05)


CSS = """
  :root { --ground:#faf9f7; --surface:#ffffff; --surface-alt:#f0eeea;
    --ink:#1a1815; --ink-muted:#6b6560; --accent:#8c4a2f; --accent-soft:#f2e5de;
    --rule:#e2ddd6; --hit:#1f6b4f; --hit-soft:#e2f0ea;
    --shadow:0 1px 2px rgba(26,24,21,.05), 0 10px 30px rgba(26,24,21,.06); }
  @media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
    --ground:#14120f; --surface:#1c1a16; --surface-alt:#231f1a; --ink:#eae5de;
    --ink-muted:#9d958c; --accent:#d9865f; --accent-soft:#2c1f18; --rule:#2e2922;
    --hit:#63c39c; --hit-soft:#163027;
    --shadow:0 1px 2px rgba(0,0,0,.5), 0 10px 30px rgba(0,0,0,.4); } }
  :root[data-theme="dark"] { --ground:#14120f; --surface:#1c1a16;
    --surface-alt:#231f1a; --ink:#eae5de; --ink-muted:#9d958c; --accent:#d9865f;
    --accent-soft:#2c1f18; --rule:#2e2922; --hit:#63c39c; --hit-soft:#163027;
    --shadow:0 1px 2px rgba(0,0,0,.5), 0 10px 30px rgba(0,0,0,.4); }
  *,*::before,*::after { box-sizing:border-box; }
  body { margin:0; background:var(--ground); color:var(--ink);
    font-family:system-ui,-apple-system,"Segoe UI",sans-serif; font-size:17px;
    line-height:1.68; -webkit-font-smoothing:antialiased; }
  .shell { max-width:1120px; margin:0 auto;
    padding:clamp(2rem,5vw,4.5rem) clamp(1rem,4vw,2.5rem) 5rem;
    display:flex; flex-direction:column; gap:3.4rem; }
  .prose { max-width:66ch; display:flex; flex-direction:column; gap:1.05rem; }
  h1,h2,h3 { font-family:Georgia,"Iowan Old Style",serif; font-weight:600;
    text-wrap:balance; margin:0; letter-spacing:-.012em; }
  h1 { font-size:clamp(2.1rem,4.6vw,3.05rem); line-height:1.1; }
  h2 { font-size:clamp(1.35rem,2.6vw,1.85rem); line-height:1.22; }
  h3 { font-size:1.08rem; }
  p { margin:0; }
  .step { font-size:.72rem; text-transform:uppercase; letter-spacing:.16em;
    font-weight:700; color:var(--accent); margin-bottom:.7rem; }
  .lede { font-size:1.2rem; color:var(--ink-muted); }
  .muted { color:var(--ink-muted); }
  header { border-bottom:1px solid var(--rule); padding-bottom:2.4rem; }
  .keypoint { margin-top:1.9rem; padding:1.2rem 1.4rem; background:var(--accent-soft);
    border-left:3px solid var(--accent); border-radius:0 6px 6px 0; max-width:66ch; }
  section { display:flex; flex-direction:column; gap:1.3rem; }
  .cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(255px,1fr));
    gap:1.1rem; }
  .card { background:var(--surface); border:1px solid var(--rule); border-radius:9px;
    padding:1.3rem 1.4rem; box-shadow:var(--shadow); display:flex;
    flex-direction:column; gap:.55rem; }
  .card h3 { color:var(--accent); }
  .card .big { font-size:2.1rem; font-weight:600; font-variant-numeric:tabular-nums;
    letter-spacing:-.02em; line-height:1.1; }
  .card .sub { font-size:.84rem; color:var(--ink-muted); }
  .card p:last-child { font-size:.9rem; color:var(--ink-muted);
    border-top:1px solid var(--rule); padding-top:.75rem; }
  figure { margin:0; background:var(--surface); border:1px solid var(--rule);
    border-radius:9px; overflow:hidden; box-shadow:var(--shadow); }
  figure img { display:block; width:100%; height:auto; background:#fff; }
  figcaption { padding:1rem 1.35rem 1.25rem; font-size:.9rem; color:var(--ink-muted);
    border-top:1px solid var(--rule); }
  figcaption b { color:var(--ink); font-weight:600; }
  .scroller { overflow-x:auto; }
  table { width:100%; border-collapse:collapse; font-size:.92rem;
    font-variant-numeric:tabular-nums; max-width:62ch; }
  th,td { text-align:left; padding:.42rem .8rem; border-bottom:1px solid var(--rule); }
  thead th { font-size:.78rem; font-weight:600; color:var(--ink-muted); }
  tbody th { font-weight:500; white-space:nowrap; }
  .num { text-align:right; white-space:nowrap; }
  td.hit { color:var(--hit); font-weight:600; }
  td.bar { width:44%; }
  td.bar span { display:block; height:9px; border-radius:5px;
    background:var(--accent); opacity:.75; }
  .notes { background:var(--surface-alt); border-radius:9px; padding:1.5rem 1.7rem;
    max-width:66ch; }
  .notes ul { margin:.8rem 0 0; padding-left:1.15rem; display:grid; gap:.6rem; }
  .notes li { color:var(--ink-muted); font-size:.95rem; }
  footer { border-top:1px solid var(--rule); padding-top:1.5rem; font-size:.87rem;
    color:var(--ink-muted); max-width:66ch; }
  code { font-family:ui-monospace,Menlo,monospace; font-size:.86em;
    background:var(--surface-alt); padding:.1rem .34rem; border-radius:4px; }
  a { color:var(--accent); }
  a:focus-visible { outline:2px solid var(--accent); outline-offset:2px; }
"""


def story():
    means = "".join(
        f'<tr><th scope="row">{e.capitalize()}</th><td class="num">{z:.3f}</td>'
        f'<td class="bar"><span style="width:{max(2, z / .0943 * 100):.0f}%"></span></td></tr>'
        for e, z in F["vii_beta_means"])
    label = {"fear-sad": "Fear vs sadness", "happy-sad": "Happiness vs sadness",
             "neutral-fear": "Fear vs neutral", "neutral-happy": "Happiness vs neutral"}
    contrasts = "".join(
        f'<tr><th scope="row">{label[k]}</th><td class="num">{abs(v[0]):.3f}</td>'
        f'<td class="num hit">{v[1]:.4g}</td></tr>'
        for k, v in F["vii_beta_sig"].items() if k in label)
    cl = N["clusters"]
    cluster_rows = "".join(
        f'<tr><th scope="row">{k.split("-")[0].capitalize()} vs {k.split("-")[1]}</th>'
        f'<td class="num">{v[0]}</td><td class="num hit">{v[1]}</td>'
        f'<td class="num">{v[2]}</td></tr>'
        for k, v in sorted(cl.items(), key=lambda x: -x[1][1])[:6])
    d = N["direction"]
    dir_rows = "".join(
        f'<tr><th scope="row">{NICE[ds]}</th>'
        f'<td class="num">{d["isc|beta"].get(ds, float("nan")):+.3f}</td>'
        f'<td class="num">{d["fc|beta"].get(ds, float("nan")):+.3f}</td>'
        f'<td class="num">{d["fc|alpha"].get(ds, float("nan")):+.3f}</td></tr>'
        for ds in DS)
    i = N["intensity"]
    return f"""<title>What Emotion Does to Brain Synchrony</title>
<style>{CSS}</style>
<div class="shell">
  <header>
    <p class="step">Six datasets · 262 recordings · one question</p>
    <h1>When people watch the same film, their brains move together — and emotion
      changes how much</h1>
    <p class="lede">We measured brain connectivity three different ways across six
      EEG datasets. One of the three gives an answer that survives every check, it
      has a location on the head, and it runs opposite to what happens inside a
      single brain.</p>
    <div class="keypoint">
      <p><strong>The finding in one sentence:</strong> in the beta rhythm, people's
      brain activity rises and falls more in step when they watch emotional films
      than neutral ones — most for fear and happiness, least for sadness — while
      each individual brain becomes <em>less</em> internally connected.</p>
    </div>
  </header>

  <section class="prose">
    <p class="step">Step 1 · What we measured</p>
    <h2>Three ways to ask "is the brain connected?"</h2>
    <p>All three use the same signal: how much power each electrode has in a
      frequency band, measured every four seconds while someone watches a film.
      What differs is <em>whose</em> signals get compared.</p>
  </section>

  <div class="cards">
    <article class="card">
      <h3>ISC — you versus other people</h3>
      <p class="sub">Same electrode, different people</p>
      <p>Does my activity at electrode Fz rise and fall at the same moments as
      everyone else's Fz? This only picks up responses driven by the film, because
      my blinks and fidgets do not line up with yours.</p>
    </article>
    <article class="card">
      <h3>ISFC — crossed, between people</h3>
      <p class="sub">Different electrodes, different people</p>
      <p>Does my Fz track your Pz? Same idea, comparing across locations rather
      than matching them.</p>
    </article>
    <article class="card">
      <h3>FC — you versus yourself</h3>
      <p class="sub">Different electrodes, same person</p>
      <p>Do my own Fz and Pz move together? The most common measure in the field,
      but it has no protection against artifacts: anything that shifts my signal
      shifts this number.</p>
    </article>
  </div>

  <section class="prose">
    <p class="step">Step 2 · What held up</p>
    <h2>One measure is stable. One falls apart.</h2>
    <p>Here is how many emotion effects each measure produced, out of thirty
      possible combinations of frequency band and dataset. We also ran everything a
      second time with a completely different method for removing blinks and muscle
      artifact, as a check that these are not products of the cleaning.</p>
  </section>

  <div class="cards">
    <article class="card">
      <h3>ISC</h3><p class="big">{count('isc')}</p>
      <p class="sub">of 30 · the most, and the most stable</p>
      <p>The only measure whose count did not shift at all when the artifact
        method changed.</p>
    </article>
    <article class="card">
      <h3>FC</h3><p class="big">{count('fc')}</p>
      <p class="sub">of 30 · nearly as many</p>
      <p>Held up better than expected given it has no built-in protection against
        artifacts.</p>
    </article>
    <article class="card">
      <h3>ISFC</h3><p class="big">{count('isfc')}</p>
      <p class="sub">of 30 · barely anything</p>
      <p>The two it finds are in different bands in different datasets, so nothing
        replicates.</p>
    </article>
  </div>

  <figure>
    <img src="{uri('full_picture_summary_v3_iclabel')}" alt="Grid of emotion effects across measures, bands and datasets.">
    <figcaption><b>Everything at once.</b> Each square is one frequency band in one
      dataset. Coloured and bold means the effect survived correction for multiple
      testing. Read across a row for which bands carry a measure, down a column for
      which datasets agree. Beta is the only band appearing in all three.</figcaption>
  </figure>

  <section class="prose">
    <p class="step">Step 3 · The pattern</p>
    <h2>Fear and happiness at the top, sadness next to neutral</h2>
    <p>In SEED-VII, our largest dataset, beta synchrony lines up in a clear order.
      Fear and happiness sit at the top, sadness at the bottom, and neutral films
      lowest of all. Sadness is statistically indistinguishable from neutral.</p>
    <p>Fear and happiness feel like opposites, so if the brain were tracking
      <em>which</em> emotion it was, they should not sit together.</p>
  </section>

  <div class="scroller"><table>
    <thead><tr><th>Emotion</th><th class="num">Score</th><th></th></tr></thead>
    <tbody>{means}</tbody></table></div>
  <div class="scroller"><table>
    <thead><tr><th>Comparison</th><th class="num">Size</th><th class="num">p</th></tr></thead>
    <tbody>{contrasts}</tbody></table></div>

  <figure>
    <img src="{uri('beta_isc_adjusted_means_v3_iclabel')}" alt="Dot and interval plot of beta ISC by emotion in three datasets.">
    <figcaption><b>The same ordering, three datasets.</b> Each dot is one emotion,
      the line is its uncertainty, the open circle is neutral. In SEED-VII and
      SEED-V neutral sits at the bottom.</figcaption>
  </figure>

  <section class="prose">
    <p class="step">Step 4 · Where on the head</p>
    <h2>The effect has a location</h2>
    <p>Everything above averages across the whole head, which cannot say
      <em>where</em>. So we repeated the analysis at each of the 62 electrodes
      separately and corrected across all of them.</p>
    <p>It localises. What matters is not just how many electrodes survive but
      whether they sit together: electrodes are close enough that a real effect
      should appear at neighbours too, so a lone survivor with no significant
      neighbour is what noise looks like.</p>
  </section>

  <div class="scroller"><table>
    <thead><tr><th>Comparison</th><th class="num">Electrodes</th>
      <th class="num">Largest patch</th><th class="num">Lone</th></tr></thead>
    <tbody>{cluster_rows}</tbody></table></div>

  <figure>
    <img src="{uri('channel_isc_SEED_VII_beta_v3_iclabel')}" alt="Scalp maps per emotion pair with surviving electrodes circled.">
    <figcaption><b>Every emotion pair, electrode by electrode.</b> One colour scale
      across all panels, so the same colour means the same effect size everywhere.
      Red means the first emotion produced more synchrony, blue the second.
      Circled electrodes survive correction across all 62. Compare
      <i>Fear − sad</i> with <i>Neutral − fear</i>: the same central territory in
      opposite colours, because fear sits at the top of the ordering and neutral at
      the bottom. The patch is central and posterior, <b>not</b> frontal — blink
      artifact lives at the front, so the location is itself evidence this is not
      left-over eye movement.</figcaption>
  </figure>

  <section class="prose">
    <p class="step">Step 5 · A dataset that misled us</p>
    <h2>One published dataset ships without eye channels</h2>
    <p>SEED-IV is missing the electrodes normally used to detect blinks, so
      standard cleaning removed <strong>no</strong> eye artifacts from it. When we
      switched to a method that finds blinks from their scalp pattern instead, its
      emotion effects collapsed — the slow-wave effect went from clearly
      significant to nothing at all.</p>
    <p>Blinks are slow, front-of-head events, which is exactly the signature you
      would expect if the effect had been blinks all along. The components removed
      sat three times more strongly over the front of the head than genuine brain
      components did.</p>
    <div class="keypoint">
      <p>SEED-IV is widely used. Anyone analysing it with standard tools is
      silently getting no eye-artifact correction.</p>
    </div>
  </section>

  <section class="prose">
    <p class="step">Step 6 · What did not work</p>
    <h2>The effect we started with did not replicate</h2>
    <p>The project began with a promising finding in SEED-VII: a cross-electrode
      difference between fear and disgust. We pre-registered a test of it in SEED-V
      before looking at any SEED-V results. It failed — fear exceeded disgust in
      only 5 of 16 people.</p>
  </section>

  <figure>
    <img src="{uri('locked_beta_isfc_cross_dataset')}" alt="The locked fear contrast across three datasets.">
    <figcaption><b>A clean negative.</b> The original effect and the pre-registered
      replication that did not find it. This is the strongest methodological
      contribution in the project, because the test was specified in
      advance.</figcaption>
  </figure>

  <section class="prose">
    <p class="step">Step 7 · Two measures, opposite directions</p>
    <h2>Emotion aligns people and de-couples each brain</h2>
    <p>Emotional films raise synchrony <em>between</em> people and lower
      connectivity <em>within</em> a person. That flip holds in every dataset we
      have, including the small ones where it does not reach significance alone.</p>
    <p>This is harder to explain away than either result on its own. Something that
      merely made emotional films noisier would push both measures the same way.
      Pushing them in opposite directions is not what noise does.</p>
  </section>

  <div class="scroller"><table>
    <thead><tr><th>Dataset</th><th class="num">Between people, beta</th>
      <th class="num">Within a person, beta</th>
      <th class="num">Within a person, alpha</th></tr></thead>
    <tbody>{dir_rows}</tbody></table></div>

  <figure>
    <img src="{uri('isc_vs_fc_summary')}" alt="Emotional minus neutral for three measures across six datasets.">
    <figcaption><b>The sign flips.</b> Bars right of zero mean emotional films
      scored higher than neutral. In the left panel every bar points right; in the
      other two nearly every bar points left. Grey bars did not reach significance
      alone but point the same way.</figcaption>
  </figure>

  <section class="prose">
    <p class="step">Step 8 · Whose feeling matters</p>
    <h2>Feeling it more goes with being more in step</h2>
    <p>Everyone rated how strongly they felt each film. That gives two numbers per
      viewing: what everyone agreed about the film, and how far one viewer sat from
      that agreement.</p>
    <p>Films that <em>everyone</em> called intense did not produce more synchrony
      (effect {i['clip_beta']:+.4f}, p = {i['clip_holm']:.2g}). But a viewer who
      found a film more intense than their peers was more in step with the group
      ({i['person_beta']:+.4f}, p = {i['person_holm']:.3g}), in beta specifically.
      So this is about the viewer's state, not the film's properties — closer to
      attention than to raw intensity.</p>
    <p>It is small, and we found it only after a planned test failed, so it is
      exploratory. It modulates the main result; it does not explain it.</p>
  </section>

  <figure>
    <img src="{uri('intensity_isc')}" alt="How a viewer's own rating relates to their synchrony.">
    <figcaption><b>The viewer, not the film.</b> Left: one film, twenty viewers, and
      how far each sat from the average. Middle: only the viewer's own deviation
      predicts synchrony, and only in beta — every grey bar crosses zero. Right: the
      relationship itself, viewers grouped into fifths.</figcaption>
  </figure>

  <section>
    <h2>What we would and would not claim</h2>
    <div class="notes">
      <p><strong>Supported:</strong></p>
      <ul>
        <li>Emotional films produce more beta synchrony between viewers than neutral
          films, in three of six datasets, unaffected by how the data were cleaned.</li>
        <li>Fear and happiness produce more than sadness in our largest dataset;
          sadness is indistinguishable from neutral.</li>
        <li>The effect localises to a connected central-to-posterior patch of 8 to 14
          electrodes surviving electrode-wise correction, in the two best-powered
          datasets.</li>
        <li>Emotional films lower within-person connectivity while raising
          between-person synchrony, consistently across all six datasets.</li>
        <li>SEED-IV's emotion effects were substantially eye artifact, because it
          ships without the channels needed to remove them.</li>
        <li>The original cross-electrode fear effect did not replicate in a
          pre-registered test.</li>
      </ul>
      <p style="margin-top:1.1rem"><strong>Not supported:</strong></p>
      <ul>
        <li>That this distinguishes one emotion from another in general. Only one
          dataset separates emotions, and only along an intensity ordering.</li>
        <li>That arousal is the cause. We tested this directly against participants'
          own intensity ratings and it failed: how intensely a film was felt explains
          almost none of the categorical difference.</li>
        <li>That the located patch corresponds to a brain region. These are 62 scalp
          sensors without source localisation.</li>
        <li>Any network or hub finding. We tested those and they were either
          uninterpretable or an artifact of the method; they are not reported.</li>
      </ul>
    </div>
  </section>

  <footer>
    <p>All models are crossed mixed effects with random intercepts for participant,
      participant-session and film clip, adjusted for session and clip length, with
      Holm correction across outcomes and false-discovery-rate correction across
      electrodes. Figures and statistics regenerate from the scripts in
      <code>src/</code>; outputs are in
      <code>derivatives/connectivity/ICLABEL_COMPARISON/</code>.</p>
  </footer>
</div>
"""


def band_table(measure, filename_metric):
    rows = []
    for ds in DS:
        cells = []
        for b in BANDS:
            p = F[measure]["v3_iclabel"].get(ds, {}).get(b)
            if p is None:
                cells.append('<td class="num">&mdash;</td>')
            elif p < .05:
                cells.append(f'<td class="num hit">{p:.3g}</td>')
            else:
                cells.append('<td class="num muted">n/s</td>')
        rows.append(f'<tr><th scope="row">{NICE[ds]}</th>{"".join(cells)}</tr>')
    head = "".join(f"<th>{b}</th>" for b in BANDS)
    return (f'<div class="scroller"><table><thead><tr><th>Dataset</th>{head}</tr>'
            f'</thead><tbody>{"".join(rows)}</tbody></table></div>')


def technical():
    d = N["direction"]
    dir_rows = "".join(
        f'<tr><th scope="row">{NICE[ds]}</th>'
        f'<td class="num">{d["isc|beta"].get(ds, float("nan")):+.3f}</td>'
        f'<td class="num">{d["fc|beta"].get(ds, float("nan")):+.3f}</td>'
        f'<td class="num">{d["fc|alpha"].get(ds, float("nan")):+.3f}</td></tr>'
        for ds in DS)
    cl = N["clusters"]
    cluster_rows = "".join(
        f'<tr><th scope="row">{k.replace("-", " &minus; ")}</th>'
        f'<td class="num">{v[0]}</td><td class="num hit">{v[1]}</td>'
        f'<td class="num">{v[2]}</td></tr>'
        for k, v in sorted(cl.items(), key=lambda x: -x[1][1])[:8])
    return f"""<title>Three Measures, Six Datasets</title>
<style>{CSS}</style>
<div class="shell">
  <header>
    <p class="step">Technical companion &middot; ICLabel pipeline</p>
    <h1>Emotion effects survive in inter-subject correlation, not in cross-channel
      connectivity</h1>
    <p class="lede">Three connectivity measures fitted over the same six datasets
      with the same models. Same-channel ISC yields the most effects and is
      untouched by changing the artifact pipeline; cross-channel |ISFC| yields
      almost none.</p>
    <div class="keypoint">
      <p><strong>Two structural results:</strong> the bands separate by measure
      &mdash; alpha appears only within participants, gamma only between them, beta
      in both &mdash; and the two surviving measures move in <em>opposite</em>
      directions for emotion.</p>
    </div>
  </header>

  <section>
    <h2>Effects per measure</h2>
    <p class="prose muted">Each measure is tested in five bands across six datasets,
      so 30 cells. A cell counts when its Holm-corrected omnibus emotion test
      survives.</p>
    <div class="cards">
      <article class="card"><h3>same-channel ISC</h3>
        <p class="big">{count('isc')}</p><p class="sub">of 30</p>
        <p>Unchanged when the artifact pipeline is replaced entirely.</p></article>
      <article class="card"><h3>within-subject |FC|</h3>
        <p class="big">{count('fc')}</p><p class="sub">of 30</p>
        <p>Corrected within its own five-outcome family, so a lighter bar than the
          other two.</p></article>
      <article class="card"><h3>cross-channel |ISFC|</h3>
        <p class="big">{count('isfc')}</p><p class="sub">of 30</p>
        <p>Different band in each dataset; nothing replicates.</p></article>
    </div>
  </section>

  <figure>
    <img src="{{fp}}" alt="Grid of emotion effects across measures, bands and datasets.">
    <figcaption><b>Every measure, band and dataset.</b> Bold values survive Holm
      correction. The FC block is empty for SEED-V and SEED-IV, which carry some of
      the strongest ISC effects &mdash; the two measures disagree about which
      datasets show emotion effects.</figcaption>
  </figure>

  <section>
    <h2>Same-channel ISC</h2>
    {{isc_table}}
  </section>
  <section>
    <h2>Within-subject |FC|</h2>
    {{fc_table}}
  </section>
  <section>
    <h2>Cross-channel |ISFC|</h2>
    {{isfc_table}}
  </section>

  <section>
    <h2>The direction flips between measures</h2>
    <p class="prose muted">Emotional minus neutral, in Fisher-z units. Positive means
      emotional clips scored higher.</p>
    <div class="scroller"><table>
      <thead><tr><th>Dataset</th><th class="num">ISC beta</th>
        <th class="num">FC beta</th><th class="num">FC alpha</th></tr></thead>
      <tbody>{dir_rows}</tbody></table></div>
    <p class="prose muted">Six of six positive for ISC beta, six of six negative for
      FC alpha. The sign is consistent even where the individual dataset does not
      reach significance, which a sign test alone puts at p = .031 per column.</p>
  </section>

  <figure>
    <img src="{{flip}}" alt="Emotional minus neutral across measures and datasets.">
    <figcaption><b>Opposite signs.</b> Grey bars did not reach significance
      individually but point the same way as the coloured ones.</figcaption>
  </figure>

  <section>
    <h2>Electrode-wise localisation, SEED-VII beta</h2>
    <p class="prose muted">Each of the 62 electrodes fitted with the same crossed
      mixed model, corrected with Benjamini-Hochberg across channels within a band
      and contrast. A genuine effect should form a connected patch, since
      neighbouring electrodes share signal through volume conduction.</p>
    <div class="scroller"><table>
      <thead><tr><th>Contrast</th><th class="num">Electrodes</th>
        <th class="num">Largest patch</th><th class="num">Isolated</th></tr></thead>
      <tbody>{cluster_rows}</tbody></table></div>
  </section>

  <figure>
    <img src="{{ch}}" alt="Channel-wise ISC contrast maps with surviving electrodes circled.">
    <figcaption><b>Where the effect sits.</b> Shared colour scale across panels.
      Circled electrodes survive FDR across all 62. The territory is central and
      posterior, not frontal, which is the location argument against residual
      ocular artifact.</figcaption>
  </figure>

  <section>
    <h2>Reading this carefully</h2>
    <div class="notes">
      <ul>
        <li><b>Correction families differ.</b> ISC and |ISFC| share a ten-outcome
          Holm family; FC is corrected within its own five-outcome family, so its
          count is mildly flattered.</li>
        <li><b>ISC is intrinsically more artifact-resistant than FC.</b> Artifacts
          are participant-specific, so inflating ISC requires something time-locked
          <i>across</i> people. FC has no such protection.</li>
        <li><b>SEED-V gamma does not localise.</b> Its channel-wise result covers
          58 to 59 of 62 electrodes, which is a whole-scalp shift rather than a
          location, and gamma is the muscle band.</li>
        <li><b>Scalp maps outside the electrode-wise analysis are descriptive.</b>
          Only the channel-wise models above support electrode-level claims.</li>
      </ul>
    </div>
  </section>

  <footer>
    <p>Crossed mixed effects with participant, participant-session and clip random
      intercepts, adjusted for session and clip duration. Statistics and figures
      regenerate from <code>src/</code>; outputs in
      <code>derivatives/connectivity/ICLABEL_COMPARISON/</code>.</p>
  </footer>
</div>
""".replace("{fp}", uri("full_picture_summary_v3_iclabel")) \
   .replace("{flip}", uri("isc_vs_fc_summary")) \
   .replace("{ch}", uri("channel_isc_SEED_VII_beta_v3_iclabel")) \
   .replace("{isc_table}", band_table("isc", "same_channel_mean_z")) \
   .replace("{fc_table}", band_table("fc", "within_subject_mean_abs_z")) \
   .replace("{isfc_table}", band_table("isfc", "cross_channel_mean_abs_z"))


METHODS_CSS = """
  :root { --ground:#fbfaf8; --surface:#ffffff; --surface-alt:#f1efec; --ink:#191714;
    --ink-muted:#67615a; --accent:#7d4a2c; --rule:#e3ded7; }
  @media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
    --ground:#131110; --surface:#1b1917; --surface-alt:#221f1c; --ink:#e9e4dd;
    --ink-muted:#9a938a; --accent:#d08a63; --rule:#2d2823; } }
  :root[data-theme="dark"] { --ground:#131110; --surface:#1b1917;
    --surface-alt:#221f1c; --ink:#e9e4dd; --ink-muted:#9a938a; --accent:#d08a63;
    --rule:#2d2823; }
  *,*::before,*::after { box-sizing:border-box; }
  body { margin:0; background:var(--ground); color:var(--ink);
    font-family:system-ui,-apple-system,"Segoe UI",sans-serif; font-size:17px;
    line-height:1.72; -webkit-font-smoothing:antialiased; }
  .shell { max-width:74ch; margin:0 auto;
    padding:clamp(2rem,5vw,4rem) clamp(1rem,4vw,2rem) 5rem; }
  header { border-bottom:1px solid var(--rule); padding-bottom:2rem;
    margin-bottom:2.4rem; }
  .eyebrow { font-size:.72rem; text-transform:uppercase; letter-spacing:.16em;
    font-weight:700; color:var(--accent); margin:0 0 .8rem; }
  h1 { font-family:Georgia,serif; font-size:clamp(2rem,4.4vw,2.7rem);
    line-height:1.14; margin:0; letter-spacing:-.012em; font-weight:600; }
  .lede { font-size:1.12rem; color:var(--ink-muted); margin:1rem 0 0; }
  h2 { font-family:Georgia,serif; font-size:1.42rem; font-weight:600;
    margin:2.6rem 0 .9rem; padding-top:1.4rem; border-top:1px solid var(--rule);
    text-wrap:balance; letter-spacing:-.01em; }
  h2:first-of-type { border-top:none; padding-top:0; }
  p { margin:0 0 1.05rem; }
  ul { margin:0 0 1.05rem; padding-left:1.2rem; display:grid; gap:.5rem; }
  li { color:var(--ink-muted); }
  strong { color:var(--ink); font-weight:650; }
  code { font-family:ui-monospace,Menlo,monospace; font-size:.87em;
    background:var(--surface-alt); padding:.12rem .36rem; border-radius:4px; }
  pre { background:var(--surface-alt); border:1px solid var(--rule);
    border-left:3px solid var(--accent); border-radius:8px; padding:1.1rem 1.3rem;
    overflow-x:auto; margin:0 0 1.05rem; }
  pre code { background:none; padding:0; font-size:.9rem; line-height:1.55; }
  .scroller { overflow-x:auto; margin:0 0 1.15rem; }
  table { width:100%; border-collapse:collapse; font-size:.93rem; }
  th,td { text-align:left; padding:.5rem .8rem; border-bottom:1px solid var(--rule);
    vertical-align:top; }
  thead th { font-size:.79rem; font-weight:650; color:var(--ink-muted);
    text-transform:uppercase; letter-spacing:.05em; }
"""


def methods():
    """Render METHODS.md, whose constructs are headings, paragraphs, lists,
    tables and fenced blocks."""
    import html as _html
    import re as _re
    md = (ROOT / "METHODS.md").read_text()

    def inline(t):
        t = _html.escape(t)
        t = _re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
        t = _re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", t)
        t = _re.sub(r"(?<![*\w])\*([^*]+)\*(?![*\w])", r"<em>\1</em>", t)
        return t

    out, lines, i = [], md.split("\n"), 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            block, i = [], i + 1
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(_html.escape(lines[i])); i += 1
            out.append("<pre><code>" + "\n".join(block) + "</code></pre>"); i += 1
            continue
        if line.startswith("| "):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i]); i += 1
            cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
            t = ('<div class="scroller"><table><thead><tr>'
                 + "".join(f"<th>{inline(c)}</th>" for c in cells[0])
                 + "</tr></thead><tbody>")
            for r in cells[2:]:
                t += "<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>"
            out.append(t + "</tbody></table></div>")
            continue
        if line.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(lines[i][2:]); i += 1
            out.append("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in items)
                       + "</ul>")
            continue
        if line.startswith("## "):
            out.append(f"<h2>{inline(line[3:])}</h2>"); i += 1; continue
        if line.startswith("# ") or not line.strip():
            i += 1; continue
        para = [line]; i += 1
        while i < len(lines) and lines[i].strip() and lines[i][0] not in "|-#`":
            para.append(lines[i]); i += 1
        text = " ".join(para)
        if text.startswith("Written to be readable"):
            continue
        out.append(f"<p>{inline(text)}</p>")

    return f"""<title>How the Analysis Was Done</title>
<style>{METHODS_CSS}</style>
<div class="shell">
  <header>
    <p class="eyebrow">Methods</p>
    <h1>How the analysis was done</h1>
    <p class="lede">Written to be followed without a background in EEG connectivity
      or mixed-effects models. Each section states what was done and then why, so
      the reasoning can be checked rather than taken on trust.</p>
  </header>
  {"".join(out)}
</div>
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=SCR)
    a = p.parse_args()
    for name, builder in (("story.html", story), ("technical.html", technical),
                          ("methods.html", methods)):
        page = builder()
        (a.out / name).write_text(page)
        print(f"wrote {a.out / name} ({len(page) / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
