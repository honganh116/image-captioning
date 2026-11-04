from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

def compute_bleu_scores(references: list[list[list[str]]], hypotheses: list[list[str]]) -> dict:
    smooth = SmoothingFunction().method1
    b1 = corpus_bleu(references, hypotheses, weights=(1.0, 0, 0, 0), smoothing_function=smooth)
    b2 = corpus_bleu(references, hypotheses, weights=(0.5, 0.5, 0, 0), smoothing_function=smooth)
    b3 = corpus_bleu(references, hypotheses, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smooth)
    b4 = corpus_bleu(references, hypotheses, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth)
    
    return {
        "BLEU-1": b1 * 100,
        "BLEU-2": b2 * 100,
        "BLEU-3": b3 * 100,
        "BLEU-4": b4 * 100
    }