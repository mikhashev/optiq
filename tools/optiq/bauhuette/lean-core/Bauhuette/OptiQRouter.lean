/-!
Applied OptiQ `router_fit` WLS properties formalized over `Rat` (pure Lean 4.36 `Init`).
Covers ridge trace-proportional scale invariance, exact early exit on `Wd = 0`,
variance-floor agreement and weight bounds, max-1 weight normalization invariance,
and canonical `var -> 0+` limit behavior.
-/

namespace Bauhuette
namespace OptiQRouter

def sumFin (m : Nat) (f : Fin m → Rat) : Rat :=
  (List.finRange m).foldl (fun acc i => acc + f i) 0

private theorem foldl_add_shift {α : Type} (l : List α) (f : α → Rat) (init : Rat) :
    l.foldl (fun acc i => acc + f i) init = init + l.foldl (fun acc i => acc + f i) 0 := by
  induction l generalizing init with
  | nil =>
    simp [Rat.add_zero]
  | cons a tl ih =>
    simp only [List.foldl]
    rw [ih (init + f a), ih (0 + f a), Rat.zero_add, Rat.add_assoc]

theorem sumFin_zero (m : Nat) : sumFin m (fun _ => 0) = 0 := by
  unfold sumFin
  induction (List.finRange m) with
  | nil => rfl
  | cons a tl ih =>
    simp only [List.foldl, Rat.zero_add]
    exact ih

theorem sumFin_mul_left (m : Nat) (c : Rat) (f : Fin m → Rat) :
    sumFin m (fun i => c * f i) = c * sumFin m f := by
  unfold sumFin
  induction (List.finRange m) with
  | nil =>
    simp [Rat.mul_zero]
  | cons a tl ih =>
    simp only [List.foldl]
    rw [foldl_add_shift tl (fun i => c * f i) (0 + c * f a),
        foldl_add_shift tl f (0 + f a),
        Rat.zero_add, Rat.zero_add, ih, Rat.mul_add]

theorem sumFin_mul_right (m : Nat) (f : Fin m → Rat) (c : Rat) :
    sumFin m (fun i => f i * c) = sumFin m f * c := by
  have h1 : (fun i => f i * c) = (fun i => c * f i) := by
    funext i; exact Rat.mul_comm (f i) c
  rw [h1, sumFin_mul_left, Rat.mul_comm]

theorem sumFin_add (m : Nat) (f g : Fin m → Rat) :
    sumFin m (fun i => f i + g i) = sumFin m f + sumFin m g := by
  unfold sumFin
  induction (List.finRange m) with
  | nil =>
    simp [Rat.add_zero]
  | cons a tl ih =>
    simp only [List.foldl]
    rw [foldl_add_shift tl (fun i => f i + g i) (0 + (f a + g a)),
        foldl_add_shift tl f (0 + f a),
        foldl_add_shift tl g (0 + g a),
        Rat.zero_add, Rat.zero_add, Rat.zero_add, ih]
    rw [Rat.add_assoc (f a) (g a), ← Rat.add_assoc (g a), Rat.add_comm (g a) (List.foldl _ 0 tl),
        Rat.add_assoc, ← Rat.add_assoc]

-- Weighted Gram matrix `G`, cross-moment `C`, trace, and trace-proportional ridge (`router.cpp:176-180`)

def gramEntry {T n : Nat} (w : Fin T → Rat) (X : Fin T → Fin n → Rat) (i j : Fin n) : Rat :=
  sumFin T (fun t => w t * (X t i * X t j))

def crossEntry {T E n : Nat} (w : Fin T → Rat) (Wd : Fin T → Fin E → Rat)
    (X : Fin T → Fin n → Rat) (e : Fin E) (j : Fin n) : Rat :=
  sumFin T (fun t => w t * (Wd t e * X t j))

def gramTrace {T n : Nat} (w : Fin T → Rat) (X : Fin T → Fin n → Rat) : Rat :=
  sumFin n (fun i => gramEntry w X i i)

def regGramEntry {T n : Nat} (lambda : Rat) (w : Fin T → Rat) (X : Fin T → Fin n → Rat)
    (i j : Fin n) : Rat :=
  gramEntry w X i j + if i = j then lambda * gramTrace w X else 0

/-- Normal equations `dW * G_reg = -C` (`router.cpp:173-181`). -/
def solvesNormalEq {T E n : Nat} (lambda : Rat) (w : Fin T → Rat)
    (Wd : Fin T → Fin E → Rat) (X : Fin T → Fin n → Rat) (dW : Fin E → Fin n → Rat) : Prop :=
  ∀ (e : Fin E) (j : Fin n),
    sumFin n (fun i => dW e i * regGramEntry lambda w X i j) = -crossEntry w Wd X e j

-- Theorem 1: Ridge trace-proportional scale invariance under `w ↦ c · w` (`c ≠ 0`)

theorem gramEntry_scale {T n : Nat} (c : Rat) (w : Fin T → Rat)
    (X : Fin T → Fin n → Rat) (i j : Fin n) :
    gramEntry (fun t => c * w t) X i j = c * gramEntry w X i j := by
  unfold gramEntry
  have h : (fun t => c * w t * (X t i * X t j)) = (fun t => c * (w t * (X t i * X t j))) := by
    funext t; exact Rat.mul_assoc c (w t) (X t i * X t j)
  rw [h, sumFin_mul_left]

theorem crossEntry_scale {T E n : Nat} (c : Rat) (w : Fin T → Rat)
    (Wd : Fin T → Fin E → Rat) (X : Fin T → Fin n → Rat) (e : Fin E) (j : Fin n) :
    crossEntry (fun t => c * w t) Wd X e j = c * crossEntry w Wd X e j := by
  unfold crossEntry
  have h : (fun t => c * w t * (Wd t e * X t j)) = (fun t => c * (w t * (Wd t e * X t j))) := by
    funext t; exact Rat.mul_assoc c (w t) (Wd t e * X t j)
  rw [h, sumFin_mul_left]

theorem gramTrace_scale {T n : Nat} (c : Rat) (w : Fin T → Rat) (X : Fin T → Fin n → Rat) :
    gramTrace (fun t => c * w t) X = c * gramTrace w X := by
  unfold gramTrace
  have h : (fun i => gramEntry (fun t => c * w t) X i i) = (fun i => c * gramEntry w X i i) := by
    funext i; exact gramEntry_scale c w X i i
  rw [h, sumFin_mul_left]

theorem regGramEntry_scale {T n : Nat} (lambda c : Rat) (w : Fin T → Rat)
    (X : Fin T → Fin n → Rat) (i j : Fin n) :
    regGramEntry lambda (fun t => c * w t) X i j = c * regGramEntry lambda w X i j := by
  unfold regGramEntry
  rw [gramEntry_scale, gramTrace_scale]
  by_cases hij : i = j
  · subst hij
    simp only [ite_true]
    rw [Rat.mul_add, ← Rat.mul_assoc c lambda, Rat.mul_comm c lambda, Rat.mul_assoc]
  · simp only [hij, ite_false, Rat.add_zero]

private theorem rat_mul_left_cancel {c a b : Rat} (hc : c ≠ 0) (h : c * a = c * b) : a = b := by
  have h1 : c⁻¹ * (c * a) = c⁻¹ * (c * b) := congrArg (c⁻¹ * ·) h
  rw [← Rat.mul_assoc, ← Rat.mul_assoc, Rat.inv_mul_cancel c hc, Rat.one_mul, Rat.one_mul] at h1
  exact h1

theorem solvesNormalEq_scale_iff {T E n : Nat} (lambda : Rat) {c : Rat} (hc : c ≠ 0)
    (w : Fin T → Rat) (Wd : Fin T → Fin E → Rat) (X : Fin T → Fin n → Rat)
    (dW : Fin E → Fin n → Rat) :
    solvesNormalEq lambda (fun t => c * w t) Wd X dW ↔ solvesNormalEq lambda w Wd X dW := by
  unfold solvesNormalEq
  constructor
  · intro h e j
    have hej := h e j
    have hL : sumFin n (fun i => dW e i * regGramEntry lambda (fun t => c * w t) X i j) =
              c * sumFin n (fun i => dW e i * regGramEntry lambda w X i j) := by
      have hf : (fun i => dW e i * regGramEntry lambda (fun t => c * w t) X i j) =
                (fun i => c * (dW e i * regGramEntry lambda w X i j)) := by
        funext i
        rw [regGramEntry_scale, ← Rat.mul_assoc, Rat.mul_comm (dW e i) c, Rat.mul_assoc]
      rw [hf, sumFin_mul_left]
    rw [hL, crossEntry_scale, ← Rat.mul_neg] at hej
    exact rat_mul_left_cancel hc hej
  · intro h e j
    have hL : sumFin n (fun i => dW e i * regGramEntry lambda (fun t => c * w t) X i j) =
              c * sumFin n (fun i => dW e i * regGramEntry lambda w X i j) := by
      have hf : (fun i => dW e i * regGramEntry lambda (fun t => c * w t) X i j) =
                (fun i => c * (dW e i * regGramEntry lambda w X i j)) := by
        funext i
        rw [regGramEntry_scale, ← Rat.mul_assoc, Rat.mul_comm (dW e i) c, Rat.mul_assoc]
      rw [hf, sumFin_mul_left]
    rw [hL, h e j, crossEntry_scale, Rat.mul_neg]

-- Theorem 2: Exact early exit when `Wd ≡ 0` across all tokens and experts

theorem early_exit_zero_drift_exact {T E n : Nat} (lambda : Rat) (w : Fin T → Rat)
    (Wd : Fin T → Fin E → Rat) (X : Fin T → Fin n → Rat)
    (hWd : ∀ t e, Wd t e = 0) :
    solvesNormalEq lambda w Wd X (fun _ _ => 0) := by
  intro e j
  have hL : (fun i => (0 : Rat) * regGramEntry lambda w X i j) = (fun _ => 0) := by
    funext i; exact Rat.zero_mul _
  have hR : (fun t => w t * (Wd t e * X t j)) = (fun _ => 0) := by
    funext t; rw [hWd t e, Rat.zero_mul, Rat.mul_zero]
  unfold crossEntry
  rw [hL, hR, sumFin_zero, sumFin_zero]
  decide

-- Theorem 3: Variance-floor policy `w_floor(g, var, tau_sq) = 1 / (g^2 + max(var, tau_sq))`

def wOrig (g var : Rat) : Rat := 1 / (g * g + var)

def wFloor (g var tauSq : Rat) : Rat := 1 / (g * g + max var tauSq)

private theorem rat_lt_of_lt_of_le {a b c : Rat} (h1 : a < b) (h2 : b ≤ c) : a < c := by
  grind

private theorem rat_le_max_right (a b : Rat) : b ≤ max a b := by
  rw [Rat.max_def]
  split
  · exact Rat.le_refl
  · grind

private theorem rat_max_eq_left {a b : Rat} (h : b ≤ a) : max a b = a := by
  rw [Rat.max_def]
  split
  · exact Rat.le_antisymm h (by assumption)
  · rfl

private theorem rat_sq_nonneg (g : Rat) : 0 ≤ g * g := by
  by_cases h : 0 ≤ g
  · exact Rat.mul_nonneg h h
  · have hp : 0 ≤ -g := by grind
    have hsq : (-g) * (-g) = g * g := by
      rw [Rat.neg_mul, Rat.mul_neg, Rat.neg_neg]
    rw [← hsq]
    exact Rat.mul_nonneg hp hp

private theorem rat_inv_pos {a : Rat} (ha : 0 < a) : 0 < a⁻¹ := by
  by_cases h : 0 < a⁻¹
  · exact h
  · exfalso
    have hle : a⁻¹ ≤ 0 := Rat.not_lt.mp h
    have h0 : a * a⁻¹ ≤ a * 0 := Rat.mul_le_mul_of_nonneg_left hle (Rat.le_of_lt ha)
    rw [Rat.mul_inv_cancel a (Rat.ne_of_gt ha), Rat.mul_zero] at h0
    exact absurd h0 (by decide)

private theorem rat_one_div_pos {a : Rat} (ha : 0 < a) : 0 < 1 / a := by
  rw [Rat.div_def, Rat.one_mul]
  exact rat_inv_pos ha

private theorem rat_div_le_div_of_le_left {a b c : Rat} (ha : 0 < a) (hab : a ≤ b) (hc : 0 ≤ c) :
    c / b ≤ c / a := by
  have hb : 0 < b := rat_lt_of_lt_of_le ha hab
  have hinv : b⁻¹ ≤ a⁻¹ := by
    have h1 : a * b⁻¹ ≤ b * b⁻¹ := Rat.mul_le_mul_of_nonneg_right hab (Rat.le_of_lt (rat_inv_pos hb))
    rw [Rat.mul_inv_cancel b (Rat.ne_of_gt hb)] at h1
    have h2 : a⁻¹ * (a * b⁻¹) ≤ a⁻¹ * 1 := Rat.mul_le_mul_of_nonneg_left h1 (Rat.le_of_lt (rat_inv_pos ha))
    rw [← Rat.mul_assoc, Rat.inv_mul_cancel a (Rat.ne_of_gt ha), Rat.one_mul, Rat.mul_one] at h2
    exact h2
  rw [Rat.div_def, Rat.div_def]
  exact Rat.mul_le_mul_of_nonneg_left hinv hc

theorem wFloor_denom_pos (g var : Rat) {tauSq : Rat} (ht : 0 < tauSq) :
    0 < g * g + max var tauSq := by
  have hmax : tauSq ≤ max var tauSq := rat_le_max_right var tauSq
  have hsq : 0 ≤ g * g := rat_sq_nonneg g
  grind

theorem wFloor_pos (g var : Rat) {tauSq : Rat} (ht : 0 < tauSq) :
    0 < wFloor g var tauSq :=
  rat_one_div_pos (wFloor_denom_pos g var ht)

theorem wFloor_le_inv_tauSq (g var : Rat) {tauSq : Rat} (ht : 0 < tauSq) :
    wFloor g var tauSq ≤ 1 / tauSq := by
  unfold wFloor
  have hmax : tauSq ≤ max var tauSq := rat_le_max_right var tauSq
  have hsq : 0 ≤ g * g := rat_sq_nonneg g
  have h1 : tauSq ≤ g * g + max var tauSq := by grind
  exact rat_div_le_div_of_le_left ht h1 (by decide)

theorem wFloor_eq_wOrig_of_ge (g : Rat) {var tauSq : Rat} (h : tauSq ≤ var) :
    wFloor g var tauSq = wOrig g var := by
  unfold wFloor wOrig
  rw [rat_max_eq_left h]

theorem wFloor_ratio_bound (g1 g2 gMax var : Rat) {tauSq : Rat} (ht : 0 < tauSq)
    (hg : g1 * g1 ≤ gMax * gMax) :
    wFloor g2 var tauSq / wFloor g1 var tauSq ≤ 1 + (gMax * gMax) / tauSq := by
  unfold wFloor
  let d1 : Rat := g1 * g1 + max var tauSq
  let d2 : Rat := g2 * g2 + max var tauSq
  change (1 / d2) / (1 / d1) ≤ 1 + (gMax * gMax) / tauSq
  have hd1 : 0 < d1 := wFloor_denom_pos g1 var ht
  have hd2 : 0 < d2 := wFloor_denom_pos g2 var ht
  have hne1 : d1 ≠ 0 := Rat.ne_of_gt hd1
  have hquot : (1 / d2) / (1 / d1) = d1 / d2 := by
    rw [Rat.div_def, Rat.div_def, Rat.div_def, Rat.one_mul, Rat.one_mul]
    have hinv1 : d1⁻¹⁻¹ = d1 := by
      have hi : d1⁻¹ ≠ 0 := Rat.ne_of_gt (rat_inv_pos hd1)
      have h := congrArg (d1 * ·) (Rat.mul_inv_cancel d1⁻¹ hi)
      rw [← Rat.mul_assoc, Rat.mul_inv_cancel d1 hne1, Rat.one_mul, Rat.mul_one] at h
      exact h
    rw [hinv1, Rat.mul_comm, ← Rat.div_def]
  rw [hquot]
  have hm : tauSq ≤ max var tauSq := rat_le_max_right var tauSq
  have hm_pos : 0 < max var tauSq := rat_lt_of_lt_of_le ht hm
  have hsq2 : 0 ≤ g2 * g2 := rat_sq_nonneg g2
  have hm_le_d2 : max var tauSq ≤ d2 := by grind
  have hstep1 : d1 / d2 ≤ d1 / max var tauSq :=
    rat_div_le_div_of_le_left hm_pos hm_le_d2 (Rat.le_of_lt hd1)
  have hsplit : d1 / max var tauSq = (g1 * g1) / max var tauSq + 1 := by
    show (g1 * g1 + max var tauSq) / max var tauSq = (g1 * g1) / max var tauSq + 1
    rw [Rat.div_def, Rat.add_mul, Rat.mul_inv_cancel (max var tauSq) (Rat.ne_of_gt hm_pos), Rat.div_def]
  have hstep2 : (g1 * g1) / max var tauSq ≤ (gMax * gMax) / tauSq := by
    have ha : (g1 * g1) / max var tauSq ≤ (gMax * gMax) / max var tauSq := by
      rw [Rat.div_def, Rat.div_def]
      exact Rat.mul_le_mul_of_nonneg_right hg (Rat.le_of_lt (rat_inv_pos hm_pos))
    have hb : (gMax * gMax) / max var tauSq ≤ (gMax * gMax) / tauSq :=
      rat_div_le_div_of_le_left ht hm (rat_sq_nonneg gMax)
    exact Rat.le_trans ha hb
  grind

/-- Universal distribution-independent dynamic-range bound for the max-gap relative floor
    `tauSq = rel * gMax^2` (`rel > 0`, `gMax ≠ 0`): `w_max / w_min ≤ 1 + 1 / rel`. -/
theorem wFloor_relMax_ratio_bound (g1 g2 gMax var rel : Rat)
    (hrel : 0 < rel) (hgMax : gMax ≠ 0) (hg : g1 * g1 ≤ gMax * gMax) :
    wFloor g2 var (rel * (gMax * gMax)) / wFloor g1 var (rel * (gMax * gMax)) ≤ 1 + 1 / rel := by
  have hg2_pos : 0 < gMax * gMax := by
    by_cases hp : 0 < gMax
    · exact Rat.mul_pos hp hp
    · have hnp : 0 < -gMax := by grind
      have hsq : (-gMax) * (-gMax) = gMax * gMax := by rw [Rat.neg_mul, Rat.mul_neg, Rat.neg_neg]
      rw [← hsq]; exact Rat.mul_pos hnp hnp
  have ht : 0 < rel * (gMax * gMax) := Rat.mul_pos hrel hg2_pos
  have hbound := wFloor_ratio_bound g1 g2 gMax var ht hg
  have hsimp : (gMax * gMax) / (rel * (gMax * gMax)) = 1 / rel := by
    have hne_r : rel ≠ 0 := Rat.ne_of_gt hrel
    have hne_g : gMax * gMax ≠ 0 := Rat.ne_of_gt hg2_pos
    have hne_rg : rel * (gMax * gMax) ≠ 0 := Rat.ne_of_gt ht
    have hmul : (1 / rel) * (rel * (gMax * gMax)) = gMax * gMax := by
      rw [Rat.div_def, Rat.one_mul, ← Rat.mul_assoc, Rat.inv_mul_cancel rel hne_r, Rat.one_mul]
    have hdiv := congrArg (· * (rel * (gMax * gMax))⁻¹) hmul.symm
    rw [Rat.mul_assoc (1 / rel) (rel * (gMax * gMax)) (rel * (gMax * gMax))⁻¹,
        Rat.mul_inv_cancel (rel * (gMax * gMax)) hne_rg, Rat.mul_one, ← Rat.div_def] at hdiv
    exact hdiv
  rw [hsimp] at hbound
  exact hbound

-- Theorem 4: Always-on max-1 weight normalization (`0 < w_norm <= 1` and exact solution invariance)

def wNorm (mMin g varEff : Rat) : Rat := mMin * (1 / (g * g + varEff))

theorem wNorm_bounds {mMin g varEff : Rat} (hm : 0 < mMin) (hle : mMin ≤ g * g + varEff) :
    0 < wNorm mMin g varEff ∧ wNorm mMin g varEff ≤ 1 := by
  unfold wNorm
  have hd : 0 < g * g + varEff := rat_lt_of_lt_of_le hm hle
  constructor
  · exact Rat.mul_pos hm (rat_one_div_pos hd)
  · have h1 : mMin * (g * g + varEff)⁻¹ ≤ (g * g + varEff) * (g * g + varEff)⁻¹ :=
      Rat.mul_le_mul_of_nonneg_right hle (Rat.le_of_lt (rat_inv_pos hd))
    rw [Rat.mul_inv_cancel _ (Rat.ne_of_gt hd)] at h1
    simpa [Rat.div_def, Rat.one_mul] using h1

theorem wNorm_preserves_normalEq {T E n : Nat} (lambda : Rat) {mMin : Rat} (hm : 0 < mMin)
    (g : Fin T → Rat) (varEff : Rat)
    (Wd : Fin T → Fin E → Rat) (X : Fin T → Fin n → Rat) (dW : Fin E → Fin n → Rat) :
    solvesNormalEq lambda (fun t => wNorm mMin (g t) varEff) Wd X dW ↔
    solvesNormalEq lambda (fun t => 1 / (g t * g t + varEff)) Wd X dW := by
  exact solvesNormalEq_scale_iff lambda (Rat.ne_of_gt hm)
    (fun t => 1 / (g t * g t + varEff)) Wd X dW

-- Theorem 5: Canonical `var -> 0+` limit behavior (`var / (g^2 + var)`)

theorem canonical_limit_zero_gap {var : Rat} (hv : 0 < var) :
    var / (0 * 0 + var) = 1 := by
  rw [Rat.zero_mul, Rat.zero_add, Rat.div_def, Rat.mul_inv_cancel var (Rat.ne_of_gt hv)]

theorem canonical_limit_nonzero_gap_bound {g var : Rat} (hg : g ≠ 0) (hv : 0 < var) :
    0 < var / (g * g + var) ∧ var / (g * g + var) ≤ var / (g * g) := by
  have hg2 : 0 < g * g := by
    by_cases hp : 0 < g
    · exact Rat.mul_pos hp hp
    · have hnp : 0 < -g := by grind
      have hsq : (-g) * (-g) = g * g := by rw [Rat.neg_mul, Rat.mul_neg, Rat.neg_neg]
      rw [← hsq]
      exact Rat.mul_pos hnp hnp
  have hden : 0 < g * g + var := by grind
  have hle : g * g ≤ g * g + var := by grind
  constructor
  · rw [Rat.div_def]
    exact Rat.mul_pos hv (rat_inv_pos hden)
  · exact rat_div_le_div_of_le_left hg2 hle (Rat.le_of_lt hv)

end OptiQRouter
end Bauhuette
