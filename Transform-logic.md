Below are some notes I took while trying to backtrack the code to vectorize it. 

Notation:
* $N_f$: Number of frequency bins (`Nf`)
* $N_t$: Number of time bins (`Nt`)
* $X_{in}$: Input frequency-domain data (`data` or `freq_strain`)
* $\Phi$: Fourier-domain phase factors (`phif`)
* $D$: Temporary array for IFFT input (`DX`)
* $D_{trans}$: Output of IFFT (`DX_trans`)
* $W$: Wavelet transform output (`wave`)
* $W_{in}$: Input wavelet coefficients for inverse transform (`wave_in`)
* $P$: Temporary array for FFT input (`prefactor2s`)
* $F_{trans}$: Output of FFT (`fft_prefactor2s`)
* $R$: Reconstructed frequency-domain output (`res`)
* We use the ONE-SIDED FFT


---

## Numpy Freq-Wavelet Forward Transform

[Code](https://github.com/pywavelet/pywavelet/blob/main/src/pywavelet/transforms/numpy/forward/from_freq.py)

The forward transform takes frequency-domain input data and converts it into time-frequency wavelet coefficients.

### 1. Overall Structure: `transform_wavelet_freq_helper` and `__core`

The `transform_wavelet_freq_helper` function initializes the output `wave` array and a temporary array `DX`, then calls the JIT-compiled `__core` function.

The `__core` function iterates through each "frequency bin" $f_{bin}$ from $0$ to $N_f$. 


For each $f_{bin}$, it performs the following steps:
1.  **Prepare for IFFT**: Calls `__fill_wave_1` to populate the temporary array $D$.
2.  **Inverse Fast Fourier Transform (IFFT)**: Applies the IFFT to $D$.
3.  **Unpack Results**: Calls `__fill_wave_2` to store the IFFT output $D_{trans}$ into the final output $W$.

The IFFT operation can be mathematically represented as:
$$D_{trans}[n] = \frac{1}{N_t} \sum_{k=0}^{N_t-1} D[k] e^{j 2\pi k n / N_t} \quad \text{for } n = 0, 1, \dots, N_t-1$$
In the code, this is `np.fft.ifft(DX, Nt)`.

### 2. Preparing for IFFT: `__fill_wave_1`

[code](https://github.com/pywavelet/pywavelet/blob/ad2ec946d3522fe648e0a5c33490c3f3aff2f4df/src/pywavelet/transforms/numpy/forward/from_freq.py#L82)

This function constructs the frequency-domain array $D$ for the current $f_{bin}$ using segments of the input data $X_{in}$ and the phase factors $\Phi$. This process can be interpreted as applying a frequency-domain filter and re-arranging coefficients.

The central index for $D$ (where DC or base frequency components are placed) is $i_{base} = \lfloor N_t/2 \rfloor$.
The base index for accessing $X_{in}$ related to the current $f_{bin}$ is $jj_{base} = f_{bin} \cdot \lfloor N_t/2 \rfloor$.

**Special handling for the center component:**

If $f_{bin} = 0$ or $f_{bin} = N_f$:

- $$D[i_{base}] = \frac{1}{2} \Phi[0] \cdot X_{in}[jj_{base}]$$

Else ($0 < f_{bin} < N_f$):

- $$D[i_{base}] = \Phi[0] \cdot X_{in}[jj_{base}]$$

**Loop for other components:**


A loop iterates for $jj$ from 
- $start = jj_{base} + 1 - \lfloor N_t/2 \rfloor$ to 
- $end = jj_{base} + \lfloor N_t/2 \rfloor - 1$.

This is kindof like doing an np roll... I think?

Within this loop, two indices are calculated:

- $j = |jj - jj_{base}|$ 
   - This indexes into the $\Phi$ array, representing a frequency offset from the center of the current window
- $i = i_{base} - jj_{base} + jj$ 
   - This maps the original global index $jj$ to a new local index $i$ within the $D$ array, effectively shifting the data.

**Conditional assignments within the loop:**

_First, we deal with Nyquist and 0 fbin_

If 
$(f_{bin} = N_f \text{ and } jj > jj_{base})$ 
or 
$(f_{bin} = 0 \text{ and } jj < jj_{base})$:

- $$D[i] = 0$$

Else if $j \neq 0$ (i.e., not the center component already handled above):

- $$D[i] = \Phi[j] \cdot X_{in}[jj]$$


This process effectively creates a windowed and shifted version of the input frequency data, multiplied filter $\Phi$, preparing it for the IFFT to yield time-domain wavelet coefficients for a specific $f_{bin}$. 

Surely this can be done using np.roll?! 


### 3. Unpacking IFFT Results: `__fill_wave_2`

This function takes the time-domain IFFT output $D_{trans}$ and unpacks its real and imaginary components (the Cnms) into the appropriate locations in the final real-valued wavelet coefficient matrix $W$.


_0-frequency component, stored in even rows of the first column_

If $f_{bin} = 0$: 
- For $n = 0, 2, \dots, N_t-2$:
- $$W[n, 0] = \text{Re}(D_{trans}[n]) \cdot \sqrt{2}$$


_Nyquist-frequency component, stored in odd rows of the first column_
If $f_{bin} = N_f$: 
- For $n = 0, 2, \dots, N_t-2$:
- $$W[n+1, 0] = \text{Re}(D_{trans}[n]) \cdot \sqrt{2}$$

_Note the use of `n+1` for the row index, **interleaving** with the $f_{bin}=0$ components in the first column_

_Intermediate frequency components_

if ($0 < f_{bin} < N_f$): 
- For $n = 0, 1, \dots, N_t-1$:
    - If $(n + f_{bin}) \pmod 2 \neq 0$ (i.e., $n+f_{bin}$ is odd):
        - $$W[n, f_{bin}] = -\text{Im}(D_{trans}[n])$$
    - Else ($n+f_{bin}$ is even):
        - $$W[n, f_{bin}] = \text{Re}(D_{trans}[n])$$

This unpacking scheme stores the real part or the negative imaginary part of the complex time-domain coefficients, depending on the parity (even/odd) of $n+f_{bin}$, into the real-valued wavelet output matrix $W$. 

I think Matt+Cornish did this for efficient storage of real-valued coefficients.

---

## NumPy Wavelet-Freq Inverse Transform

[Code](https://github.com/pywavelet/pywavelet/blob/main/src/pywavelet/transforms/numpy/inverse/to_freq.py)

The inverse transform reconstructs the original frequency-domain data from the wavelet coefficients.

### 1. Overall Structure: `inverse_wavelet_freq_helper_fast` and `__core`


The `inverse_wavelet_freq_helper_fast` function prepares the input wavelet coefficients $W_{in}$ (by transposing) and initializes temporary arrays $P$ and $R$. It then calls the JIT-compiled `__core` function.

The `__core` function iterates through each "frequency bin" $m$ from $0$ to $N_f$. For each $m$, it performs the following steps:

1.  **Prepare for FFT**: Calls `__pack_wave_inverse` to populate the temporary array $P$.
2.  **Fast Fourier Transform (FFT)**: Applies the FFT to $P$.
3.  **Unpack Results**: Calls `__unpack_wave_inverse` to accumulate the FFT output $F_{trans}$ into the final reconstructed frequency-domain array $R$.

The FFT operation can be mathematically represented as:

$$F_{trans}[k] = \sum_{n=0}^{N_t-1} P[n] e^{-j 2\pi k n / N_t} \quad \text{for } k = 0, 1, \dots, N_t-1$$

In the code, this is `np.fft.fft(prefactor2s)`.

### 2. Packing Wavelet Coefficients: `__pack_wave_inverse`

This function takes the real-valued wavelet coefficients from $W_{in}$ and reconstructs the complex time-domain array $P$ for the current $m$ (corresponding to $f_{bin}$). This is the inverse of the `__fill_wave_2` operation.

If $m = 0$:

- For $n = 0, 1, \dots, N_t-1$:

- $$P[n] = \frac{1}{\sqrt{2}} W_{in}[(2n) \pmod{N_t}, 0]$$

This retrieves the even-indexed rows from the first column of $W_{in}$ and scales them.

- If $m = N_f$:

- For $n = 0, 1, \dots, N_t-1$:

- $$P[n] = \frac{1}{\sqrt{2}} W_{in}[(2n) \pmod{N_t} + 1, 0]$$

This retrieves the odd-indexed rows from the first column of $W_{in}$ and scales them.

Else ($0 < m < N_f$):

- For $n = 0, 1, \dots, N_t-1$:

  - If $(n + m) \pmod 2 \neq 0$ (i.e., $n+m$ is odd):

    - $$P[n] = -imag \cdot W_{in}[n, m]$$

  - Else ($n+m$ is even):

    - $$P[n] = W_{in}[n, m]$$

This reconstructs the REAL time-domain signal $P[n]$ (and undoes Cnm?)

- If $W_{in}[n, m]$ was the real part of $D_{trans}[n]$, $P[n]$ becomes the real part. 

- If $W_{in}[n,m]$ was the negative imaginary part of $D_{trans}[n]$, then $P[n]$ becomes $-imag$ times the imaginary part (since $W_{in}[n, m] = -\text{Im}(D_{trans}[n]) \implies P[n] = -imag(-\text{Im}(D_{trans}[n])) = \text{Re}(D_{trans}[n])$).

I thnk this is how the time-domain $D_{trans}$ was originally stored.



### 3. Unpacking FFT Results: `__unpack_wave_inverse`


This function takes the frequency-domain FFT output $F_{trans}$ and accumulates its components into the final reconstructed frequency-domain array $R$. This is the inverse of the `__fill_wave_1` operation.

The array $R$ is initialized to zeros and values are added to it, signifying an accumulation or summation process over the different $m$ (or $f_{bin}$) contributions.

If $m = 0$ or $m = N_f$:

- For $i_{ind} = 0, 1, \dots, \lfloor N_t/2 \rfloor - 1$:

- Let $i = |m \cdot \lfloor N_t/2 \rfloor - i_{ind}|$

- Let $ind3 = (2i) \pmod{N_t}$

- $$R[i] = R[i] + F_{trans}[ind3] \cdot \Phi[i_{ind}]$$

If $m = N_f$, an additional component is handled for $i_{ind} = \lfloor N_t/2 \rfloor$:

- Let $i = |m \cdot \lfloor N_t/2 \rfloor - \lfloor N_t/2 \rfloor|$


- Let $ind3 = 0$

- $$R[i] = R[i] + F_{trans}[ind3] \cdot \Phi[\lfloor N_t/2 \rfloor]$$


Else ($0 < m < N_f$):

- Let $ind31_{curr} = (N_t/2 \cdot m) \pmod{N_t}$

- Let $ind32_{curr} = (N_t/2 \cdot m) \pmod{N_t}$

For $i_{ind} = 0, 1, \dots, \lfloor N_t/2 \rfloor - 1$:

- Let $i_1 = N_t/2 \cdot m - i_{ind}$

- Let $i_2 = N_t/2 \cdot m + i_{ind}$

- Let $ind31 = (ind31_{curr} - i_{ind}) \pmod{N_t}$ (adjusted for negative results: if result is negative, add $N_t$)

- Let $ind32 = (ind32_{curr} + i_{ind}) \pmod{N_t}$

- $$R[i_1] = R[i_1] + F_{trans}[ind31] \cdot \Phi[i_{ind}]$$

- $$R[i_2] = R[i_2] + F_{trans}[ind32] \cdot \Phi[i_{ind}]$$



The operations `ind31 -= 1` and `ind32 += 1` in the original code, as they were inside the loop, indicate that `ind31` and `ind32` are decrementing and incrementing *relative* indices (or iterating through a range of indices) within the $F_{trans}$ array for each $i_{ind}$. 

The modulo operator ensures they stay within $[0, N_t-1]$.



Finally, after the loop for $0 < m < N_f$:


$$R[N_t/2 \cdot m] = F_{trans}[(N_t/2 \cdot m) \pmod{N_t}] \cdot \Phi[0]$$

This should hopefully get us back to the orginal freq domain signal

---

## Vectorized version (forward)

### Inputs

- `data`: A flattened 1D complex array of size `Nf × Nt`, representing frequency-domain data.
- `Nf`: Number of frequency bins.
- `Nt`: Number of time bins (assumed even).
- `phif`: A 1D array of real-valued wavelet filters in the frequency domain.
- `float_dtype`, `complex_dtype`: Numerical precision settings for outputs.

---

### Step 1: Build `DX` matrix of shape `(Nf+1, Nt)`

We are building a matrix `DX[f, t]` that holds wavelet coefficients in the frequency-time domain. This is indexed by both a frequency index `f ∈ {0, 1, ..., Nf}` and a time index `t ∈ {0, 1, ..., Nt-1}`.

#### a. Center time bin contribution (`t = Nt // 2`)

We extract the central (zero-offset) time bin for each frequency bin:

```math
DX[f, Nt//2] = φ₀ × data[f × (Nt//2)]
```

- For edge frequencies `f=0` and `f=Nf`, we divide the result by 2 to account for Hermitian symmetry:

```math
DX[f, Nt//2] = DX[f, Nt//2] / 2 \quad \text{if } f=0 \text{ or } f=Nf
```

This populates the central column (time index) of the `DX` matrix.

#### b. Off-center contributions (`t ≠ Nt//2`)

We define a range of offsets:

```python
offs = jnp.arange(1 - half, half)
```

This gives the range of time displacements around the central bin (excluding center).

The frequency-time indices for each contribution are:

```math
jj[f, j] = f × (Nt//2) + offset_j
ii[j] = Nt//2 + offset_j
```

Then, we populate `DX[f, ii[j]]` with:

```math
DX[f, ii[j]] = φ_{|offset_j|} × data[jj[f, j]]
```

However, for Nyquist (`f = Nf`) and DC (`f = 0`) bins, we zero out invalid contributions (e.g. Nyquist can't support positive offsets and DC can't support negative offsets).

---

### Step 2: Inverse FFT

We perform an inverse FFT along the time axis of the `DX` matrix:

```math
DXt = IFFT(DX, axis=1)
```

This gives us a time-series-like structure for each frequency index.

---

### Step 3: Reorganize into Real-Valued Wavelet Matrix

We now build the final `wave` matrix of shape `(Nt, Nf)`, real-valued.

#### a. DC Component (`f=0`)

- Even time indices go to `Re(DXt[0, evens]) × √2`
- Odd time indices go to `Re(DXt[Nf, evens]) × √2` (Nyquist)

```math
wave[2n, 0] = √2 × Re(DXt[0, 2n]) \\
wave[2n+1, 0] = √2 × Re(DXt[Nf, 2n])
```

This splits the DC and Nyquist contributions between even and odd rows.

#### b. Intermediate frequencies (`1 ≤ f < Nf`)

We extract the real and imaginary parts of `DXt[f, :]`:

```math
Re = real(DXt[f, :])
Im = imag(DXt[f, :])
```

Then, for each `f` and `t`, we apply the wavelet unpacking logic based on parity of `f + t`:

```math
wave[t, f] = 
  \begin{cases}
    -Im[t] & \text{if } f \text{ odd and } t+f \text{ odd} \\
    +Im[t] & \text{if } f \text{ even and } t+f \text{ odd} \\
    +Re[t] & \text{otherwise}
  \end{cases}
```



This logic handles the separation of real and imaginary parts based on wavelet symmetry properties and ensures that the inverse transform recovers real-valued signals.

```
     f=1    f=2    f=3    f=4    f=5    ...
t=0  Re     Re     Re     Re     Re
t=1  -Im    Im     -Im    Im     -Im
t=2  Re     Re     Re     Re     Re
t=3  -Im    Im     -Im    Im     -Im
...  alternating by parity of (t+f)


```



---

### Output

We return the transpose:

```python
return wave.T
```

This yields a matrix of shape `(Nf, Nt)` with real-valued wavelet-domain coefficients.

---

### Summary

- We construct a `(Nf+1, Nt)` frequency-time representation `DX` using wavelet filter `phif` and the original frequency-domain data.
- We apply an inverse FFT to convert to the time domain.
- We unpack the result into a real-valued wavelet matrix using symmetry and parity rules.


### Key Difference: Including Nyquist Bin in vectorized form 

In the non-vectorized form, handling the Nyquist bin (f = Nf) is often done manually or treated as a special case. 
But in the vectorized form:

    - We handle DC at f = 0
    - We handle Nyquist at f = Nf
    - So we explicitly allocate DX with shape (Nf + 1, Nt) to store both

This allows clean and uniform handling of both edge cases within the same vectorized operations, without conditionals scattered throughout the code.

**Why it's needed:**

Later in the code, we do:

```python
wave = wave.at[odds, 0].set(jnp.real(DXt[Nf, evens]) * sqrt2)
```

This is using the Nyquist bin (which lives at index Nf in DXt). So DX must have size Nf + 1 in the frequency dimension in order to store that.

**Conceptually:**

    - DX[0, :] → DC bin
    - DX[1:Nf, :] → regular frequency bins
    - DX[Nf, :] → Nyquist bin

This avoids slicing or appending separately and makes FFT/IFFT calls easier to vectorize.


HENCE, The shape is DX ∈ {(Nf+1) × Nt} because:
    - We include one extra row for the Nyquist bin.
    - This is required to unpack the transform correctly into real-valued signals, especially when separating DC and Nyquist contributions across even/odd time indices.


## Comparing vectorized and non-vectorized

| Feature	| Non-Vectorized	| Vectorized|
|----|----|----|
|DX shape	| (Nf, Nt)	|(Nf + 1, Nt)| 
|Frequency bins in DX	| f = 0 to Nf-1	|f = 0 to Nf (includes Nyquist bin)|
|Handles DC (f = 0)	| Special-case or part of loop	| DX[0, :]|
|Handles Nyquist (f = Nf)	| Often handled separately or ignored	| DX[Nf, :]|
|Time offset placement (j)	| Loop over j = -Nt//2 ... Nt//2	|Vectorized as full range at once|
|Symmetry-aware filter placement	| Manual index logic	| offs, jj, ii vectorized assignments|
|Frequency-time index coupling	| Explicit nested loops	| Computed with broadcasting/matrix ops|
|IFFT	| ifft(DX, axis=1)	| Same — just over extra row|



Non-vectorized 
```
        time →
freq  ┌────────────────────────────────┐
 ↓    │                                │
 f=0  │      DC contribution           │
 f=1  │      phif[±j] * data[...]      │
 ...  │            ...                 │
 f=Nf-1│     upper freq only           │
      └────────────────────────────────┘
```

Vectorized:
```
        time →
freq  ┌────────────────────────────────┐
 ↓    │                                │
 f=0  │      DC contribution           │
 f=1  │      phif[±j] * data[...]      │
 ...  │            ...                 │
 f=Nf │      Nyquist bin               │
      └────────────────────────────────┘
```