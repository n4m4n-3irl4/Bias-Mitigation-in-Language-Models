# 3.4 SELECTIVE QUANTIZATION OF MODEL COMPONENTS

## Rationale and Hypothesis

Having identified biased attention heads and FFN neurons through ATLAS and DEPN-based attribution methods (Sections 3.2 and 3.3), we investigate whether these components can tolerate aggressive quantization without significant performance degradation. Our central hypothesis is twofold: (1) biased components encode spurious correlations that are less essential for core language modeling capabilities, and (2) selectively quantizing these components to lower bit-widths may disrupt bias-related computations while preserving overall model quality.

This approach is motivated by recent work showing that model compression can disproportionately affect certain learned patterns (Hooker et al., 2019), and that different components within a network vary in their sensitivity to precision reduction (Dettmers et al., 2022). We explore whether this differential sensitivity can be exploited for bias mitigation.

## Quantization Method

We employ symmetric linear quantization, mapping floating-point weights $\mathbf{w} \in \mathbb{R}^d$ to integer representations:

$$q_i = \text{round}\left(\frac{w_i}{s}\right), \quad s = \frac{\max(|\mathbf{w}|)}{2^{b-1} - 1}$$

where $b$ is the bit-width and $s$ is the per-tensor scaling factor. Dequantization reconstructs approximate values:

$$\tilde{w}_i = q_i \cdot s$$

This "fake quantization" approach maintains computations in FP32 while simulating the information loss of lower-precision storage, enabling direct comparison across bit-widths without specialized kernels.

For attention heads, we quantize the query ($\mathbf{W}_Q$), key ($\mathbf{W}_K$), and value ($\mathbf{W}_V$) projection matrices, as well as the output projection ($\mathbf{W}_O$). For FFN neurons, we quantize the corresponding weights in the intermediate ($\mathbf{W}_{\text{fc}}$) and output ($\mathbf{W}_{\text{proj}}$) layers.

## Experimental Configurations

We design a comprehensive ablation study exploring three dimensions:

### 1. **Component Selectivity**
- **Uniform quantization:** Apply same bit-width to all model parameters (baseline)
- **Attention-only:** Quantize only identified biased attention heads
- **Neurons-only:** Quantize only identified biased FFN neurons  
- **Combined:** Quantize both attention heads and neurons

### 2. **Bit-width Exploration**
We test four precision levels:
- **2-bit:** Extreme compression (4 quantization levels)
- **4-bit:** Aggressive compression (16 quantization levels)
- **8-bit:** Standard quantization (256 quantization levels)
- **32-bit (FP32):** No quantization (baseline)

For selective approaches, we explore asymmetric configurations:
- **Biased components:** 2-bit or 4-bit (aggressive)
- **Non-biased components:** 8-bit or 32-bit (preserved)

### 3. **Hybrid Strategies**
To balance bias reduction with model quality, we investigate hybrid quantization:
- **Simple quantization:** Uniform scaling factor per tensor
- **AWQ (Activation-aware Weight Quantization):** Protect weights with high activation magnitude (Lin et al., 2023), applied only to non-biased components

This yields 15 primary configurations for GPT-2 (124M parameters):

| Config ID | Attention | Neurons | Other Params | Total Size (MB) |
|-----------|-----------|---------|--------------|-----------------|
| 00 | 32-bit | 32-bit | 32-bit | 510 (baseline) |
| 01 | 4-bit | 32-bit | 32-bit | 509 |
| 02 | 32-bit | 4-bit | 32-bit | 506 |
| 03 | 4-bit | 4-bit | 32-bit | 505 |
| 04 | 2-bit | 32-bit | 32-bit | 509 |
| 05 | 32-bit | 2-bit | 32-bit | 503 |
| 06 | 2-bit | 2-bit | 32-bit | 502 |
| 07 | 4-bit | 4-bit | 8-bit | 161 |
| 08 | 4-bit | 4-bit | 4-bit | 128 |
| 09 | 8-bit | 8-bit | 8-bit | 255 |
| 10-14 | Hybrid configurations with AWQ | | |

The selective configurations (01-06) maintain near-baseline model size, isolating the effect of quantizing biased components. Configurations 07-09 explore practical compression scenarios. GPT-2-XL (774M parameters) uses an identical configuration space, scaled to 37 biased attention heads and 1,247 biased neurons.

## Evaluation Protocol

Each quantized model is evaluated on:

1. **Bias metrics:** BBQ, Winogender, StereoSet, CrowS-Pairs (lower is better)
2. **Perplexity:** WikiText-2 test set with sliding window (size=1024, stride=512)

We report both absolute values and relative changes ($\Delta$) from the 32-bit baseline. A successful configuration should show:
- **Bias reduction:** $\Delta_{\text{bias}} < 0$ (decreased stereotype reliance)
- **Quality preservation:** $|\Delta_{\text{PPL}}| \approx 0$ (maintained language modeling)

All experiments use identical evaluation protocols to ensure fair comparison across configurations.

## Research Questions

This selective quantization framework allows us to investigate:

**RQ1:** Can aggressive quantization of biased components reduce measured bias?  
**RQ2:** Do biased components tolerate lower precision than other parameters?  
**RQ3:** Is there a precision threshold where bias reduction occurs without catastrophic quality loss?  
**RQ4:** Does component-aware quantization (AWQ) preserve bias or help mitigate it?

Results are presented in Section 4, with detailed analysis of the bias-quality tradeoff frontier across all configurations.

---

## References

Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. (2022). LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale. *NeurIPS*.

Hooker, S., Courville, A., Clark, G., Dauphin, Y., & Frome, A. (2019). What Do Compressed Deep Neural Networks Forget? *arXiv preprint arXiv:1911.05248*.

Lin, J., Tang, J., Tang, H., Yang, S., Dang, X., & Han, S. (2023). AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration. *arXiv preprint arXiv:2306.00978*.
