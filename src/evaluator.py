"""
Evaluation Module

- Compares generated summaries against ground truth (gt_summary.csv)
- Computes ROUGE-1, ROUGE-2, ROUGE-L scores
- Outputs a results table
"""

import logging
import pandas as pd
from pathlib import Path
from rouge_score import rouge_scorer

logger = logging.getLogger(__name__)


class Evaluator:
    """Evaluate generated summaries against ground truth using ROUGE metrics."""

    def __init__(self):
        self.scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"],
            use_stemmer=True
        )

    def compute_rouge(self, generated: str, reference: str) -> dict:
        """
        Compute ROUGE scores for a single pair.

        Returns:
            {"rouge1": {"precision", "recall", "fmeasure"},
             "rouge2": {...},
             "rougeL": {...}}
        """
        scores = self.scorer.score(reference, generated)
        result = {}
        for metric, score in scores.items():
            result[metric] = {
                "precision": round(score.precision, 4),
                "recall": round(score.recall, 4),
                "fmeasure": round(score.fmeasure, 4)
            }
        return result

    def evaluate_all(self, generated_summaries: dict, gt_file: str,
                     filename_col: str = "filename",
                     summary_col: str = "summary") -> pd.DataFrame:
        """
        Evaluate all generated summaries against ground truth.

        Args:
            generated_summaries: {filename: generated_summary_text}
            gt_file: Path to gt_summary.csv
            filename_col: Column name for filenames in CSV
            summary_col: Column name for reference summaries in CSV

        Returns:
            DataFrame with per-file ROUGE and BERTScore scores
        """
        gt_df = pd.read_csv(gt_file)
        logger.info(f"Loaded ground truth: {len(gt_df)} entries from {gt_file}")
        logger.info(f"Ground truth columns: {list(gt_df.columns)}")

        fnames = []
        references = []
        generated_list = []
        results_list = []

        for _, row in gt_df.iterrows():
            fname = str(row[filename_col])
            reference = str(row[summary_col])

            # Try to match the filename
            generated = generated_summaries.get(fname)
            if generated is None:
                # Try matching without extension
                stem = Path(fname).stem
                generated = generated_summaries.get(stem)

            if generated is None:
                logger.warning(f"No generated summary found for: {fname}")
                continue

            fnames.append(fname)
            references.append(reference)
            generated_list.append(generated)

            scores = self.compute_rouge(generated, reference)

            results_list.append({
                "filename": fname,
                "rouge1_f": scores["rouge1"]["fmeasure"],
                "rouge2_f": scores["rouge2"]["fmeasure"],
                "rougeL_f": scores["rougeL"]["fmeasure"],
                "rouge1_p": scores["rouge1"]["precision"],
                "rouge1_r": scores["rouge1"]["recall"],
            })

        if not fnames:
            return pd.DataFrame()

        # Compute BERTScore for all matched files
        logger.info(f"Computing BERTScore for {len(fnames)} summaries...")
        try:
            import torch
            from bert_score import score as calc_bert_score
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
            P, R, F1 = calc_bert_score(generated_list, references, lang="en", verbose=True, device=device)
            bert_f1 = F1.tolist()
            bert_p = P.tolist()
            bert_r = R.tolist()
        except Exception as e:
            logger.error(f"BERTScore calculation failed: {e}")
            bert_f1 = [0.0] * len(fnames)
            bert_p = [0.0] * len(fnames)
            bert_r = [0.0] * len(fnames)

        # Merge BERTScore into results
        for i in range(len(results_list)):
            results_list[i]["bertscore_f"] = round(bert_f1[i], 4)
            results_list[i]["bertscore_p"] = round(bert_p[i], 4)
            results_list[i]["bertscore_r"] = round(bert_r[i], 4)

        results_df = pd.DataFrame(results_list)

        if not results_df.empty:
            # Add average row
            avg = results_df.select_dtypes(include="number").mean()
            avg["filename"] = "** AVERAGE **"
            # In pandas 2.0+, better to use concat for adding a row
            results_df = pd.concat([results_df, pd.DataFrame([avg])], ignore_index=True)

            logger.info(f"\n{'='*60}")
            logger.info(f"EVALUATION RESULTS")
            logger.info(f"{'='*60}")
            logger.info(f"  ROUGE-1 F1 (avg): {avg['rouge1_f']:.4f}")
            logger.info(f"  ROUGE-2 F1 (avg): {avg['rouge2_f']:.4f}")
            logger.info(f"  ROUGE-L F1 (avg): {avg['rougeL_f']:.4f}")
            logger.info(f"  BERTScore F1 (avg): {avg['bertscore_f']:.4f}")
            logger.info(f"{'='*60}")

        return results_df
