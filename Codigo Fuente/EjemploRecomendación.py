# recommender_rules.py
from typing import List, Dict

def top_offers(segmento: int) -> List[str]:
    catalogo = {
        0: ["CROSS-SELL_A","UPSELL_B","COUPON_5"],
        1: ["UPSELL_C","RECOVERY_A","COUPON_10"],
        2: ["CROSS-SELL_B","UPSELL_A","LOYALTY_2X"]
    }
    return catalogo.get(segmento, ["COUPON_GEN"])

def recommend(segmento: int, p_compra: float) -> List[Dict]:
    base = [{"id": o, "score": 0.5} for o in top_offers(segmento)]
    # boost por propensión
    boost = 0.2 if p_compra >= 0.6 else (0.1 if p_compra >= 0.4 else 0.0)
    for r in base: r["score"] += boost
    return sorted(base, key=lambda x: x["score"], reverse=True)[:3]

if __name__ == "__main__":
    print(recommend(segmento=1, p_compra=0.58))
