# Receipt OCR and Information Extraction (CORD)

Turn a photo of a receipt into structured data (items, subtotal, tax, total) using OCR plus a layout-aware model.

**Status:** work in progress. Data exploration and the OCR baseline are done. LayoutLMv3 fine-tuning is next.

## Problem

OCR reads the characters on a receipt but does not know what they mean (is `45,500` the total, a tax or a price?). OCR also makes mistakes in numbers, which breaks any rule built on top of it. This project compares a simple OCR + rule baseline with a layout-aware model that labels each word.

## Dataset

[CORD](https://github.com/clovaai/cord): Indonesian receipt photos with word boxes and semantic labels. I use the Hugging Face version `naver-clova-ix/cord-v2`.

- 1,000 receipts, official split: 800 train / 100 validation / 100 test
- 29 classes in 4 groups: `menu`, `sub_total`, `total`, `void_menu`
- Very imbalanced: some classes have only a handful of examples, and 5 classes never appear in the test split

![Class distribution](notebooks/figures/class_distribution.png)
![Sample receipt with labeled boxes](notebooks/figures/sample_0.png)

## Approach

```
receipt image -> OCR (words + boxes) -> reading order -> LayoutLMv3 (label each word) -> structured JSON
```

- **Baseline:** EasyOCR + a hand-written rule (find the "total" line, take the number next to it)
- **Main method:** LayoutLMv3-base fine-tuned for word labeling
- **Planned comparison:** LayoutLMv3 on ground-truth OCR vs on EasyOCR output

## Baseline results (100 test receipts, EasyOCR on CPU)

| Measure | Value |
|---|---|
| OCR word recall | 0.55 |
| OCR character similarity | 0.79 |
| Total price exact match (rule-based) | 32/95 = 0.34 |

5 test receipts have no total price in the ground truth. Of the 63 failures, 40 come from OCR misreads and 23 from the rule picking the wrong number.

![OCR failure example](notebooks/figures/failure_example.png)

LayoutLMv3 results: coming soon.

## Repo structure

```
notebooks/            data exploration, baseline OCR, feasibility test
notebooks/figures/    plots and example images
notebooks/outputs/    saved EasyOCR results for the test split
```

## How to run

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Then open the notebooks in `notebooks/`. Training needs a GPU (I use a free Colab T4: about 2 minutes per epoch, 4.2 GB peak memory).

If the Hugging Face download fails on Windows, set `HF_HUB_DISABLE_XET=1` and try again.

## References

- Park et al., *CORD: A Consolidated Receipt Dataset for Post-OCR Parsing*, NeurIPS 2019 Workshop on Document Intelligence
- Huang et al., *LayoutLMv3*, 2022
- Kim et al., *Donut: OCR-free Document Understanding Transformer*, 2022
- EasyOCR (JaidedAI)