# dnb-track — "Neon Horizon"

A fully code-synthesized drum and bass track (3:30, 174 BPM, F minor), inspired by
Andy C, Bensley, Dimension, Sub Focus and Camo & Krooked.

Every sound is generated from scratch in Python (numpy/scipy): two-step breaks,
reese + sub bass, supersaw stabs and pads, breakdown keys, risers and impacts.
The minimal vocals are rendered with macOS's speech synthesizer, then pitched,
chopped and drenched in delay/reverb.

## Structure

| Section    | Bars    | Time        | Content                                      |
|------------|---------|-------------|----------------------------------------------|
| Intro      | 1–16    | 0:00–0:22   | Pads, atmosphere, filtered break, vocal wash |
| Build 1    | 17–32   | 0:22–0:44   | Drums enter, riser, vocal chops              |
| Drop 1     | 33–64   | 0:44–1:28   | Full drums, reese + sub, supersaw stabs      |
| Breakdown  | 65–80   | 1:28–1:50   | Keys, pads, main vocal phrase                |
| Build 2    | 81–88   | 1:50–2:01   | Snare roll, riser, vocal chops               |
| Drop 2     | 89–128  | 2:01–2:56   | Second drop, arp lead joins halfway          |
| Outro      | 129–152 | 2:56–3:30   | Drums thin out, pads and vocal echoes        |

## Render it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python render_track.py
```

Output: `neon_horizon.wav` (44.1 kHz, 16-bit stereo). Requires macOS for the
vocal rendering (`say`); without it the script falls back to a synthesized
choir vowel.

## Version 2

`render_track_2.py` -> `neon_horizon_2.wav` is a deeper, more atmospheric
revision built on DnB production-guide techniques:

- **Split low end**: mono sine sub (low-passed ~105 Hz, sidechained hard to
  the kick) with a separate reese mid-layer high-passed above 110 Hz carrying
  all the movement. Everything below 120 Hz is collapsed to mono; the master
  is tilted towards the low shelf.
- **Humanized drums**: round-robin hit synthesis, velocity randomization,
  micro-timing and swing, shuffled ghost snares, alternating kick patterns,
  break chops, tambourine/rim layers in the drop second-halves.
- **Atmosphere**: vinyl crackle and breathing air beds throughout, chorused
  evolving pads with filter morphing, warm low-mid pad layer, two reverb
  spaces (short room glue + long pre-delayed hall), reversed crashes into
  sections, dotted-eighth delays, counter-melody and high string line.

## Version 3

`render_track_3.py` -> `neon_horizon_3.wav` upgrades the drums, mastering
and melodic content:

- **Layered drums**: every kick is a phase-aligned sub-weight / body / click
  stack; every snare adds a tuned body, crack, air and plate-style tail layer,
  glued with saturation. Ride cymbals and extra percussion in drop second
  halves.
- **Staged mastering**: -6 dB mix headroom, gentle glue compression, a
  threshold soft clipper trimming only the top 1-2 dB of transients, then a
  lookahead limiter with a -1 dB ceiling. Loud without redlining.
- **More melody**: an anthemic lead hook answers the stabs through both
  drops, 9th-coloured pads, FM bell plucks in the intro/outro, a counter
  melody in the outro keys.
- **Fixes**: crackle halved in the intro, vocals louder with a presence lift
  and automatic pad ducking, sub raised with longer sustains, and a long
  musical fade instead of the abrupt ending.

## Version 4

`render_track_4.py` -> `neon_horizon_4.wav` extends the track to 4:03 with
three drops and much more variation:

- **Drum pattern library**: rotating 8-bar cycles of two-step, amen-style
  double kicks, the displaced-snare bar and rollers, plus ruffs, reversed
  snares into downbeats, 32nd-note jungle rolls, and conga/tamb/ride layers
  that evolve across each drop.
- **Wobble bass**: classic tempo-synced LFO wub-wub leads drop 2, plays
  giant half-note wubs under the bridge vocal, and trades 2-bar phrases with
  the reese through drop 3.
- **Dramatic drops**: every build climaxes with four-on-the-floor kicks and
  a 32nd snare roll into HALF A BAR OF SILENCE (lone vocal chop), then the
  drop slams in with an impact, crash and pitch-dive lead.
- **Structure**: intro / build / drop 1 / breakdown / build / wub drop 2 /
  halftime bridge / drop 3 (everything) / long outro with fade.
- Bell plucks removed; first vocal is now a clear forward phrase with a
  reversed swell into it; delay throws and noise sweeps at phrase turnarounds.

## Version 5

`render_track_5.py` -> `neon_horizon_5.wav` fixes the flow, refines the
wobble and adds more vocals:

- **Flow**: each 8-bar block commits to one bass idea (no more bar-by-bar
  alternation); drum variations land only at phrase ends; ghosts/ruffs are
  consistent instead of random; risers lead into breakdowns too; pads glue
  the drops; hats run through the bridge; bridge keys tie back to the
  breakdown theme.
- **Wubs**: rebuilt with a swept resonant formant (five crossfaded band-pass
  peaks riding the LFO) over a constant low body -- a true WUB WUB. Present
  in every drop: answers the reese in drop 1, leads drop 2, giant bridge
  wubs, call-response through drop 3, and a teaser under build 2.
- **Vocals**: "together we rise" before every drop, "feel the light inside"
  in intro/breakdown/outro, "closer" delay-throws at drop-2 turnarounds, and
  quiet rhythmic vocal chop textures riding the drops.
- Hook now threads through drop 2 as well, tying all three drops together.

## Version 6

`render_track_6.py` -> `neon_horizon_6.wav` adds a real plugin FX layer,
hosted headlessly with Spotify's [pedalboard](https://github.com/spotify/pedalboard):

- **TAL-Reverb-4** (free VST3, auto-installed to `~/Library/Audio/Plug-Ins/VST3`):
  the renowned plate reverb replaces the noise-IR reverbs — a lush modulated
  hall for pads/vocals/leads and a tight room for drum glue.
- **TAL-Chorus-LX** (free VST3): the Juno-60 chorus clone thickens and widens
  the pads/keys/hook bus and the reese/wub bus (lows re-monoed after).
- **JUCE effect chains**: bus compressor + tape-style saturation on the drums,
  clean tempo-synced dotted-eighth Delay on the vocal bus, glue Compressor and
  brickwall Limiter on the master.
- **Moog-style LadderFilter**: risers rebuilt as true resonant filter sweeps
  (stateful sample-accurate automation from growl to scream), and the wub bass
  refiltered through a resonant 24 dB/oct ladder riding the LFO — the classic
  squelchy wobble.

## Version 7

`render_track_7.py` -> `neon_horizon_7.wav` is modelled on a professionally
produced reference track (`examplednbsong.wav`), which was analysed for tempo,
key, structure, drum patterns, build anatomy and spectral balance:

- **Key & harmony**: transposed to G minor with the reference's Gm–Eb–Bb–F
  progression; a new anthemic main theme (long held notes, Bb4–F5 register)
  introduced in the breakdown, developed through the build, carried by drops.
- **Rolling bass**: the reese now rolls with note-level groove and slow filter
  movement (like the reference) instead of constant wobble, with a hot
  distorted mid layer filling 300 Hz–3 kHz; wubs stay as accents/switch.
- **Build anatomy** (copied from the reference): short 8-bar breakdown, then a
  long 16-bar climb — melody develops, filtered drums fade in and open up,
  snare rolls accelerate 8ths→16ths→32nds, the bassline drops out entirely,
  and a half-bar gate precedes the drop.
- **Reference-matched mix**: measured the example's drop spectrum and matched
  it band-for-band (kick/bass 60–120 Hz only ~2 dB under the sub, mids and
  presence lifted 8–14 dB over v6, air trimmed); dense accented 16th hats,
  brighter snares; two-stage clipping into the limiter for ~9 dB crest —
  drops now sit at −10 dBFS RMS like a commercial master.

## Version 8

`render_track_8.py` -> `neon_horizon_8.wav` fixes key discipline and focus:

- **In key everywhere**: v7's rolling bass riffs transposed one interval shape
  onto each chord root, producing out-of-key Gb/Db notes over the Eb/Bb/F bars
  (the "off-key / disjointed" feel). Every bass note is now snapped to
  G natural minor, and the hook and keys melodies were rewritten chord-aware —
  every held note is a chord tone or diatonic colour of the bar it sits on.
  Per-section key detection now reads G minor throughout, with out-of-scale
  chroma energy at or below the reference track's own measurement.
- **Wubs cut back**: the wobble appears only in the bridge (2:46–2:54) plus a
  single 4-bar callback in drop 3; all drops otherwise run on the one rolling
  reese voice for cohesion.
- **Vocals trimmed**: "together we rise", the "rise" chops and "feel the
  light inside" are gone; "hold on", "we are not alone" and the "closer"
  delay-throws carry the track.

## Version 9

`render_track_9.py` -> `neon_horizon_9.wav` — tuning, feel and glue:

- **Tighter tuning**: supersaw detune narrowed everywhere (stabs were spread
  ±28 cents), the keys' flat 7th-harmonic partial replaced with an in-key 6th
  harmonic, the hook's maj7 pickup corrected, drop pitch-dive shortened.
- **Intro restored**: dense drop-style 16th hats no longer leak into the
  intro/builds/outro — those sections are back on the airier 8th-note hats.
- **Vocal**: opening line is just "we're not alone", reversed swell removed.
- **Less MIDI**: the lead is performed — delayed vibrato, slow analog drift,
  portamento glides between legato notes, longer releases, breath noise and a
  soft octave-down double; keys get a detuned second voice and hammer thump.
- **Overlaid arrangement**: elements persist and stack instead of swapping at
  block boundaries — the arp threads entire drops and glues the bridge into
  drop 3, strings run through drop 1's second half, rides/tambs/congas stay
  in once they enter.

## Version 10

`render_track_10.py` -> `neon_horizon_10.wav` (4:14, 184 bars):

- **Doubled wub bridge**: the wub moment now runs 2:46–3:08 (16 bars), slow
  half-time wobble for the first 8 bars, double-rate with growl accents and
  denser hats for the back half; its callback in drop 3 is doubled to 8 bars
  too. The whole track grew by 8 bars to make room.
- **Stab riff removed**: the supersaw stabs that entered at 0:44 are gone from
  the entire song; the arp enters drop 1 earlier and the hook carries the
  melodic weight.
- Bridge polish: crash at the halfway point, keys continue through both
  halves, "we're not alone" answers "hold on", extra "closer" throw at
  drop 3's turnaround.

## Version 11

`render_track_11.py` -> `neon_horizon_11.wav`:

- **Rolling reese removed**: the buzzy note-moving bass riff that ran through
  every drop and the outro is gone from the whole song; the drops ride on the
  clean sub (anchored slightly louder), drums, hook, arp and pads. Bonus: with
  the reese's peaks gone the limiter pushes ~2 dB more density — the track now
  sits at −8.9 dBFS RMS, matching the reference exactly.
- **Wub finale doubled**: drop 3's wub section is 16 bars (3:19–3:41), slow
  half-time wobble for 8 bars then double-rate with growl accents.

## Version 12

`render_track_12.py` -> `neon_horizon_12.wav`:

- **No more redlining**: v11's clipper (tuned for the old peaky mix) was
  over-clipping once the reese was gone (drops at 7.6 dB crest, audibly
  distorted). Mastering drive backed off — drops now sit at 9.0–9.4 dB crest,
  ~−10.4 dBFS RMS, still loud but clean.
- **Prominent bass after the drops**: measurement showed the sub *level* was
  already above the reference — what was missing was audibility. New warm
  `sub_body` layer (saturated sine harmonics, 90–700 Hz, no buzzy reese
  character) makes the bassline read clearly on any speakers (+1.6 dB in the
  120–700 Hz band), and the kick-ducking on the sub is softened so the
  bassline sings between hits.

## Version 13

`render_track_13.py` -> `neon_horizon_13.wav`:

- **Builds & drops reworked**: the climax into every drop now spans four
  bars — four-on-the-floor kicks settle the pulse, snares answer on offbeat
  8ths, then a 16th roll, then an accelerating 32nd roll into one final
  accent before the half-bar gate. The rolls are dead on the grid (no swing
  or humanization jitter — that was the "out of time" feel). The drop lands
  harder: bigger impact, an answering second crash mid-bar, an accented
  first bass note and +12% drum energy in the first two bars. The pitch-dive
  "siren" after each drop is removed.
- **Bassline even more prominent**: the warm body layer is louder and wider
  (90–900 Hz), the sub bus is up another ~0.6 dB, and kick-ducking on the
  sub is softened further — drop sub band up ~1 dB over v12, still ~9 dB
  crest (clean).
- **No vocals before the first drop**: the intro "we're not alone" and the
  pre-drop "hold on" whisper are gone; the first voice now appears in the
  breakdown at 1:28.

## Version 14

`render_track_14.py` -> `neon_horizon_14.wav`:

- **Build drums locked to the grid**: the builds were cycling through the
  drop pattern library, so displaced/amen variation bars put snares a 16th
  early — that was the "slightly off beat" feel. Builds now run the plain
  two-step only, with zero swing and zero micro-timing jitter; a v13 bug
  that spilled climax open hats onto the next bar's downbeat is fixed too.
- **Clean climaxes and drops**: the v13 drop-start stack (hot impact, double
  sub accent, +12% drums, louder risers) was audibly clipping. Those gains
  are eased and the mastering drive backed off — climaxes now sit at
  10.1–11.1 dB crest and drop-starts at 9.3 dB (was 8.6), with drops still
  at ~−10.5 dBFS RMS.
- **Stray 1:39 hit removed**: build 2's filtered drums entered at bar 72
  with lone half-volume low-passed kick/snare thumps; the first two bars
  are hats-only now, so the pattern fades in without the orphan hit
  (low-band peak there down 6.4 dB).
