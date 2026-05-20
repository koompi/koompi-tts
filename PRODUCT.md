# Product

## Register

product

## Users

Four overlapping groups sharing one session pattern: open the tool, generate audio, listen, iterate.

- **Khmer content creators**: podcasters, YouTubers, journalists. Non-technical. They care about voice quality and speed, not model parameters.
- **Developers and researchers**: testing VoxCPM2 output, integrating via the `/predict` API. They read labels precisely and want predictable behavior.
- **KOOMPI team**: internal production use. Familiarity matters; efficiency matters.
- **Multilingual users**: exploring TTS in non-Khmer languages. Khmer is the headline but not the only use.

## Product Purpose

A focused audio generation tool: text in, voice out. Supports voice design (describe a voice) and voice cloning (upload a reference). Part of KOOMPI's AI infrastructure for Khmer language technology. Success: a creator pastes a script and has production-ready audio in under two minutes.

## Brand Personality

Warm, precise, confident. Not a research demo. KOOMPI builds real tools for real people.

## References

ElevenLabs: focused, clean, every control visible but not cluttered. The audio output is the hero; the form is the servant.

## Anti-references

- Generic default Gradio: grey boxes, default fonts, no visual hierarchy
- Toy / experimental aesthetic: anything that signals "research prototype" rather than "production tool"
- Heavy AI darkness: neon, glassmorphism, the "AI startup" aesthetic
- Corporate SaaS template: navy, white, hero + pricing cards

## Design Principles

1. **The output is the product.** Audio playback is the hero element. Controls exist to configure it, not to compete with it.
2. **Speak to the creator, not the engineer.** Labels and copy should make sense to someone who has never heard of CFG values. Developers can read; non-technical users cannot be lost.
3. **Production confidence.** Every spacing decision, label, and interaction should signal that this is a finished tool, not an experiment.
4. **Khmer first, globally usable.** The interface works in any language but the default voice of the product (copy, examples, tone) reflects Khmer content creation.
5. **Reduce to what's necessary.** If a control can be hidden without losing a real use case, hide it. Reveal on intent.

## Accessibility & Inclusion

WCAG AA minimum. Audio-adjacent tool: ensure the audio player has keyboard controls and accessible labels. CFG slider should have a visible numeric readout. Reference Audio upload should have a clear fallback state.
