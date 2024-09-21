

# 20 Sept ‘24 

## Things to Discuss
- What are the things we need to get done for the paper?
- How is the JAX/CuPy integration coming along?
- Code paper – can we migrate to ShowYourWork!
- Integrate links to scripts for figures, derivations.

## Meeting Notes

- **Paper**
  - Ollie is happy to move to ShowYourWork!
  - Ollie will work with Giorgio to migrate notes to the new paper draft.

- **Code**
  - Having it working with GPUs + CuPy would be awesome.
  - Concentrate on writing really good documentation.
  - Avi started working on the kernels.

- **Gaps**
  - Not having to invert a massive matrix will really help in the time-frequency domain.
  - Main ‘science case’ for the paper.

- **People to Follow Up** 
  - When Paper Draft is Close to Completion
  - **Matt Digman**: Offer him authorship.
  - **Neil Cornish**: Share + thank him; Ollie will email and mention we've written a Python version, building off Neil’s work.
  - **Sylvain Marsat**
  - **Aaron Johnston (?)**: Worked on this in the past.
  - **Michael Puerrer**: Keen to help with waveform modeling, DINGO.
  - **Michael Katz**: Global fit, wavelets.

## Next Meeting
  - **Date**: 2 weeks from now (Oct 1st week)


## Paper Outline
**Goal**: Max 15-20 pages for the paper draft.
1. **[All] Introduction**
2. **[Giorgio] Definition**
   - The WDM domain
   - What are the windows
   - The wavelet basis
   - ~~The Slow Method: WNM directly from the data stream~~
   - **The Faster Method**: Passing through xm[n] first
   - **Reverse WDM → Frequency Domain**
3. **[Giorgio+Quentin] Gravitational Wave Data Analysis** (link to the frequency domain)
   - Inner product / SNR / LnL / Fisher Matrix
   - PSD generation
   - Generating noise in WDM domain
   - Linking to frequency domain (something we must show in documentation)
4. **[Giorgio+Avi] Examples**
   - Monochromatic + Chirp signal
     - (full-blown derivation in docs)
     - The time domain
     - The frequency domain
     - The wavelet domain
   - Show a WDM’d EMRI / CBC / MBH signal in WDM domain?
     - Show runtimes.
4. **[Ollie+Avi] Case Study**
   - Gaps (with MBH / Galactic Binary)
     - Show PE with + frequency-domain analysis (windowed data)
     - Show PE with WDM-domain
   - Time-varying PSD
   - Gap + Time-varying PSD
5. **[All] Conclusions + Future Work**
   - Caveats with WDM domain
   - Reduced order basis for WDM

### Action Items
- Avi to set up ShowYourWork! for this work. (showyourwork setup pywavelet/pywavelet_paper --overleaf 66ee2484410005d67d983a5e)
- Avi to take a crack at the CuPy.
- Avi to look at Ollie's gap-wavelet code.
- Move this to a new repo in the PyWavelet organization.
- Need to do this on an actual GW signal.
- Giorgio to start moving notes → paper draft.
