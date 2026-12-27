/-!
Wheel over `Rat` (Carlström 2004), pure Lean 4.36 `Init` without Mathlib.
Formalizes total division including `inf = 1/0` and `bot = 0/0`, all 9 algebraic laws
(unconditional theorems, conditional classical laws, and verified counterexamples),
and Stage 3 calculation chains.
-/

namespace Bauhuette

inductive WheelQ where
  | fin (q : Rat)
  | inf
  | bot
  deriving DecidableEq, Repr

namespace WheelQ

abbrev embed (q : Rat) : WheelQ := .fin q

def zero : WheelQ := .fin 0
def one : WheelQ := .fin 1

def add : WheelQ → WheelQ → WheelQ
  | .fin a, .fin b => .fin (a + b)
  | .fin _, .inf   => .inf
  | .inf,   .fin _ => .inf
  | .inf,   .inf   => .bot
  | .bot,   _      => .bot
  | _,      .bot   => .bot

def neg : WheelQ → WheelQ
  | .fin a => .fin (-a)
  | .inf   => .inf
  | .bot   => .bot

def sub (x y : WheelQ) : WheelQ := add x (neg y)

def mul : WheelQ → WheelQ → WheelQ
  | .fin a, .fin b => .fin (a * b)
  | .fin a, .inf   => if a = 0 then .bot else .inf
  | .inf,   .fin b => if b = 0 then .bot else .inf
  | .inf,   .inf   => .inf
  | .bot,   _      => .bot
  | _,      .bot   => .bot

def inv : WheelQ → WheelQ
  | .fin a => if a = 0 then .inf else .fin a⁻¹
  | .inf   => .fin 0
  | .bot   => .bot

def div (x y : WheelQ) : WheelQ := mul x (inv y)

instance : Zero WheelQ := ⟨zero⟩
instance : One WheelQ := ⟨one⟩
instance : Add WheelQ := ⟨add⟩
instance : Neg WheelQ := ⟨neg⟩
instance : Sub WheelQ := ⟨sub⟩
instance : Mul WheelQ := ⟨mul⟩
instance : Div WheelQ := ⟨div⟩

-- Embedding properties

theorem embed_injective {a b : Rat} (h : embed a = embed b) : a = b := by
  injection h

theorem embed_add (a b : Rat) : embed a + embed b = embed (a + b) := rfl
theorem embed_neg (a : Rat) : -(embed a) = embed (-a) := rfl
theorem embed_sub (a b : Rat) : embed a - embed b = embed (a - b) := by
  show WheelQ.fin (a + -b) = WheelQ.fin (a - b)
  rw [Rat.sub_eq_add_neg]

theorem embed_mul (a b : Rat) : embed a * embed b = embed (a * b) := rfl

theorem embed_div_eq {a b : Rat} (hb : b ≠ 0) :
    embed a / embed b = embed (a / b) := by
  show mul (.fin a) (inv (.fin b)) = .fin (a / b)
  simp [inv, mul, hb, Rat.div_def]

theorem div_zero_nonzero {a : Rat} (ha : a ≠ 0) :
    embed a / (0 : WheelQ) = .inf := by
  show mul (.fin a) (inv (.fin 0)) = .inf
  simp [inv, mul, ha]

theorem div_zero_zero : (0 : WheelQ) / (0 : WheelQ) = .bot := by
  decide

-- Law 1: Associativity and commutativity of `+` and `*` (UNCONDITIONAL)

theorem add_comm (x y : WheelQ) : x + y = y + x := by
  cases x <;> cases y
  · show WheelQ.fin (_ + _) = WheelQ.fin (_ + _); rw [Rat.add_comm]
  all_goals rfl

theorem add_assoc (x y z : WheelQ) : (x + y) + z = x + (y + z) := by
  cases x <;> cases y <;> cases z
  · show WheelQ.fin (_ + _ + _) = WheelQ.fin (_ + (_ + _)); rw [Rat.add_assoc]
  all_goals rfl

theorem mul_comm (x y : WheelQ) : x * y = y * x := by
  cases x <;> cases y
  · show WheelQ.fin (_ * _) = WheelQ.fin (_ * _); rw [Rat.mul_comm]
  all_goals rfl

private theorem rat_mul_eq_zero_iff (a b : Rat) : a * b = 0 ↔ a = 0 ∨ b = 0 := by
  constructor
  · intro h
    by_cases ha : a = 0
    · exact Or.inl ha
    · right
      have h1 : a⁻¹ * (a * b) = a⁻¹ * 0 := congrArg (a⁻¹ * ·) h
      rw [← Rat.mul_assoc, Rat.inv_mul_cancel a ha, Rat.one_mul, Rat.mul_zero] at h1
      exact h1
  · intro h
    cases h with
    | inl ha => rw [ha, Rat.zero_mul]
    | inr hb => rw [hb, Rat.mul_zero]

theorem mul_assoc (x y z : WheelQ) : (x * y) * z = x * (y * z) := by
  cases x with
  | fin a =>
    cases y with
    | fin b =>
      cases z with
      | fin c =>
        show WheelQ.fin (a * b * c) = WheelQ.fin (a * (b * c))
        rw [Rat.mul_assoc]
      | inf =>
        show (if a * b = 0 then WheelQ.bot else WheelQ.inf) =
             mul (.fin a) (if b = 0 then WheelQ.bot else WheelQ.inf)
        by_cases ha : a = 0 <;> by_cases hb : b = 0 <;> simp [ha, hb, mul, rat_mul_eq_zero_iff]
      | bot => rfl
    | inf =>
      cases z with
      | fin c =>
        show mul (if a = 0 then WheelQ.bot else WheelQ.inf) (.fin c) =
             mul (.fin a) (if c = 0 then WheelQ.bot else WheelQ.inf)
        by_cases ha : a = 0 <;> by_cases hc : c = 0 <;> simp [ha, hc, mul]
      | inf =>
        show mul (if a = 0 then WheelQ.bot else WheelQ.inf) .inf =
             (if a = 0 then WheelQ.bot else WheelQ.inf)
        by_cases ha : a = 0 <;> simp [ha, mul]
      | bot =>
        show mul (if a = 0 then WheelQ.bot else WheelQ.inf) .bot = .bot
        by_cases ha : a = 0 <;> simp [ha, mul]
    | bot => rfl
  | inf =>
    cases y with
    | fin b =>
      cases z with
      | fin c =>
        show mul (if b = 0 then WheelQ.bot else WheelQ.inf) (.fin c) =
             (if b * c = 0 then WheelQ.bot else WheelQ.inf)
        by_cases hb : b = 0 <;> by_cases hc : c = 0 <;> simp [hb, hc, mul, rat_mul_eq_zero_iff]
      | inf =>
        show mul (if b = 0 then WheelQ.bot else WheelQ.inf) .inf =
             mul .inf (if b = 0 then WheelQ.bot else WheelQ.inf)
        by_cases hb : b = 0 <;> simp [hb, mul]
      | bot =>
        show mul (if b = 0 then WheelQ.bot else WheelQ.inf) .bot = .bot
        by_cases hb : b = 0 <;> simp [hb, mul]
    | inf =>
      cases z with
      | fin c =>
        show (if c = 0 then WheelQ.bot else WheelQ.inf) =
             mul .inf (if c = 0 then WheelQ.bot else WheelQ.inf)
        by_cases hc : c = 0 <;> simp [hc, mul]
      | inf => rfl
      | bot => rfl
    | bot => rfl
  | bot => rfl

-- Law 2: Distributivity (FAILS unconditionally; holds for finite z and in wheel form)

theorem distrib_unconditional_counterexample :
    (embed 1 + embed 1) * WheelQ.inf ≠ embed 1 * WheelQ.inf + embed 1 * WheelQ.inf := by
  have h1 : (1 : Rat) + 1 ≠ 0 := by grind
  have h2 : (1 : Rat) ≠ 0 := by decide
  change (if (1 : Rat) + 1 = 0 then WheelQ.bot else WheelQ.inf) ≠
         add (if (1 : Rat) = 0 then WheelQ.bot else WheelQ.inf)
             (if (1 : Rat) = 0 then WheelQ.bot else WheelQ.inf)
  simp [h1, h2, add]

theorem distrib_finite_right (x y : WheelQ) (c : Rat) :
    (x + y) * .fin c = x * .fin c + y * .fin c := by
  cases x with
  | fin a =>
    cases y with
    | fin b =>
      show WheelQ.fin ((a + b) * c) = WheelQ.fin (a * c + b * c)
      rw [Rat.add_mul]
    | inf =>
      show (if c = 0 then WheelQ.bot else WheelQ.inf) =
           add (.fin (a * c)) (if c = 0 then WheelQ.bot else WheelQ.inf)
      by_cases hc : c = 0 <;> simp [hc, add]
    | bot => rfl
  | inf =>
    cases y with
    | fin b =>
      show (if c = 0 then WheelQ.bot else WheelQ.inf) =
           add (if c = 0 then WheelQ.bot else WheelQ.inf) (.fin (b * c))
      by_cases hc : c = 0 <;> simp [hc, add]
    | inf =>
      show WheelQ.bot =
           add (if c = 0 then WheelQ.bot else WheelQ.inf) (if c = 0 then WheelQ.bot else WheelQ.inf)
      by_cases hc : c = 0 <;> simp [hc, add]
    | bot =>
      show WheelQ.bot = add (if c = 0 then WheelQ.bot else WheelQ.inf) .bot
      by_cases hc : c = 0 <;> simp [hc, add]
  | bot => rfl

private theorem add_bot_left (x : WheelQ) : add .bot x = .bot := by
  cases x <;> rfl

private theorem add_bot_right (x : WheelQ) : add x .bot = .bot := by
  cases x <;> rfl

theorem wheel_distrib (x y z : WheelQ) :
    (x + y) * z + 0 * z = x * z + y * z := by
  cases z with
  | fin c =>
    have h0 : (0 : WheelQ) * .fin c = 0 := by
      show WheelQ.fin (0 * c) = WheelQ.fin 0
      rw [Rat.zero_mul]
    rw [distrib_finite_right x y c, h0]
    cases x * .fin c + y * .fin c with
    | fin q => show WheelQ.fin (q + 0) = WheelQ.fin q; rw [Rat.add_zero]
    | inf => rfl
    | bot => rfl
  | inf =>
    have h0 : (0 : WheelQ) * .inf = .bot := by decide
    rw [h0]
    change add ((x + y) * .inf) .bot = add (x * .inf) (y * .inf)
    rw [add_bot_right]
    cases x with
    | fin a =>
      cases y with
      | fin b =>
        show WheelQ.bot = add (if a = 0 then WheelQ.bot else WheelQ.inf)
                              (if b = 0 then WheelQ.bot else WheelQ.inf)
        by_cases ha : a = 0 <;> by_cases hb : b = 0 <;> simp [ha, hb, add]
      | inf =>
        show WheelQ.bot = add (if a = 0 then WheelQ.bot else WheelQ.inf) .inf
        by_cases ha : a = 0 <;> simp [ha, add]
      | bot =>
        show WheelQ.bot = add (if a = 0 then WheelQ.bot else WheelQ.inf) .bot
        rw [add_bot_right]
    | inf =>
      cases y with
      | fin b =>
        show WheelQ.bot = add .inf (if b = 0 then WheelQ.bot else WheelQ.inf)
        by_cases hb : b = 0 <;> simp [hb, add]
      | inf => rfl
      | bot => rfl
    | bot =>
      cases y with
      | fin b =>
        show WheelQ.bot = add .bot (if b = 0 then WheelQ.bot else WheelQ.inf)
        rfl
      | inf => rfl
      | bot => rfl
  | bot =>
    cases x <;> cases y <;> rfl

-- Law 3: Additive neutral element (UNCONDITIONAL)

theorem add_zero (x : WheelQ) : x + 0 = x := by
  cases x with
  | fin q => show WheelQ.fin (q + 0) = WheelQ.fin q; rw [Rat.add_zero]
  | inf => rfl
  | bot => rfl

theorem zero_add (x : WheelQ) : 0 + x = x := by
  rw [add_comm, add_zero]

-- Law 4: Multiplicative neutral element (UNCONDITIONAL)

theorem mul_one (x : WheelQ) : x * 1 = x := by
  cases x with
  | fin q => show WheelQ.fin (q * 1) = WheelQ.fin q; rw [Rat.mul_one]
  | inf => decide
  | bot => rfl

theorem one_mul (x : WheelQ) : 1 * x = x := by
  rw [mul_comm, mul_one]

-- Law 5: Additive inverse `x - x = 0` (FAILS unconditionally; holds for finite x)

theorem sub_self_counterexample_inf : WheelQ.inf - WheelQ.inf ≠ 0 := by decide
theorem sub_self_counterexample_bot : WheelQ.bot - WheelQ.bot ≠ 0 := by decide

theorem sub_self_finite (q : Rat) : embed q - embed q = 0 := by
  show WheelQ.fin (q + -q) = WheelQ.fin 0
  rw [Rat.add_neg_cancel]

theorem wheel_sub_self (x : WheelQ) : x - x = 0 * x * x := by
  cases x with
  | fin q =>
    show WheelQ.fin (q + -q) = WheelQ.fin (0 * q * q)
    rw [Rat.add_neg_cancel, Rat.zero_mul, Rat.zero_mul]
  | inf => decide
  | bot => decide

-- Law 6: Multiplicative inverse `x * inv x = 1` (FAILS unconditionally; holds for finite nonzero x)

theorem mul_inv_counterexample_zero : (0 : WheelQ) * inv 0 ≠ 1 := by decide
theorem mul_inv_counterexample_inf : WheelQ.inf * inv WheelQ.inf ≠ 1 := by decide
theorem mul_inv_counterexample_bot : WheelQ.bot * inv WheelQ.bot ≠ 1 := by decide

theorem mul_inv_finite_nonzero {q : Rat} (hq : q ≠ 0) :
    embed q * inv (embed q) = 1 := by
  show mul (.fin q) (if q = 0 then .inf else .fin q⁻¹) = .fin 1
  simp [hq, mul, Rat.mul_inv_cancel q hq]

-- Law 7: Numerator recovery `(a / b) * b = a` (FAILS unconditionally; holds for finite nonzero b)

theorem div_mul_cancel_counterexample_zero :
    (embed 1 / 0) * 0 ≠ embed 1 := by decide

theorem div_mul_cancel_counterexample_inf :
    (embed 1 / WheelQ.inf) * WheelQ.inf ≠ embed 1 := by
  have h10 : (1 : Rat) * 0 = 0 := Rat.mul_zero 1
  change mul (.fin ((1 : Rat) * 0)) .inf ≠ .fin 1
  rw [h10]
  decide

theorem div_mul_cancel_finite_nonzero (a : WheelQ) {q : Rat} (hq : q ≠ 0) :
    (a / embed q) * embed q = a := by
  change (a * inv (embed q)) * embed q = a
  rw [mul_assoc, mul_comm (inv (embed q)) (embed q), mul_inv_finite_nonzero hq, mul_one]

theorem wheel_div_mul_cancel (a b : WheelQ) :
    (a / b) * b = a + 0 * b + 0 * inv b := by
  cases b with
  | fin q =>
    by_cases hq : q = 0
    · subst hq
      change mul (mul a .inf) (.fin 0) = add (add a (.fin (0 * 0))) .bot
      rw [add_bot_right]
      cases a with
      | fin r =>
        by_cases hr : r = 0 <;> simp [hr, mul]
      | inf => decide
      | bot => rfl
    · have h0b : (0 : WheelQ) * .fin q = 0 := by
        show WheelQ.fin (0 * q) = WheelQ.fin 0; rw [Rat.zero_mul]
      have h0i : (0 : WheelQ) * inv (.fin q) = 0 := by
        show mul (.fin 0) (if q = 0 then .inf else .fin q⁻¹) = .fin 0
        simp [hq, mul, Rat.zero_mul]
      rw [div_mul_cancel_finite_nonzero a hq, h0b, h0i, add_zero, add_zero]
  | inf =>
    change mul (mul a (.fin 0)) .inf = add (add a .bot) (.fin (0 * 0))
    rw [add_bot_right]
    cases a with
    | fin r =>
      show mul (.fin (r * 0)) .inf = .bot
      rw [Rat.mul_zero]; decide
    | inf => decide
    | bot => rfl
  | bot =>
    cases a <;> rfl

-- Law 8: Double inversion `inv (inv x) = x` (UNCONDITIONAL)

private theorem rat_inv_ne_zero {q : Rat} (hq : q ≠ 0) : q⁻¹ ≠ 0 := by
  intro h
  have h1 := Rat.mul_inv_cancel q hq
  rw [h, Rat.mul_zero] at h1
  exact absurd h1 (by decide)

private theorem rat_inv_inv (q : Rat) : q⁻¹⁻¹ = q := by
  by_cases hq : q = 0
  · subst hq; rw [Rat.inv_zero, Rat.inv_zero]
  · have hqi : q⁻¹ ≠ 0 := rat_inv_ne_zero hq
    have h1 : q⁻¹ * q⁻¹⁻¹ = 1 := Rat.mul_inv_cancel q⁻¹ hqi
    have h2 : q * (q⁻¹ * q⁻¹⁻¹) = q * 1 := congrArg (q * ·) h1
    rw [← Rat.mul_assoc, Rat.mul_inv_cancel q hq, Rat.one_mul, Rat.mul_one] at h2
    exact h2

theorem inv_inv (x : WheelQ) : inv (inv x) = x := by
  cases x with
  | fin q =>
    by_cases hq : q = 0
    · subst hq; decide
    · have hqi : q⁻¹ ≠ 0 := rat_inv_ne_zero hq
      simp [inv, hq, hqi, rat_inv_inv]
  | inf => decide
  | bot => decide

-- Law 9: Common-factor cancellation `(a * c) / (b * c) = a / b` (FAILS unconditionally; holds for finite nonzero c)

theorem mul_div_mul_cancel_counterexample_zero :
    (embed 1 * 0) / (embed 2 * 0) ≠ embed 1 / embed 2 := by
  have h10 : (1 : Rat) * 0 = 0 := Rat.mul_zero 1
  have h20 : (2 : Rat) * 0 = 0 := Rat.mul_zero 2
  change mul (.fin ((1 : Rat) * 0)) (inv (.fin ((2 : Rat) * 0))) ≠
         mul (.fin 1) (inv (.fin 2))
  rw [h10, h20]
  have h2 : (2 : Rat) ≠ 0 := by decide
  simp [inv, mul, h2]

theorem mul_div_mul_cancel_counterexample_inf :
    (embed 1 * WheelQ.inf) / (embed 2 * WheelQ.inf) ≠ embed 1 / embed 2 := by
  have h1 : (1 : Rat) ≠ 0 := by decide
  have h2 : (2 : Rat) ≠ 0 := by decide
  change mul (if (1 : Rat) = 0 then WheelQ.bot else WheelQ.inf)
             (inv (if (2 : Rat) = 0 then WheelQ.bot else WheelQ.inf)) ≠
         mul (.fin 1) (inv (.fin 2))
  simp [h1, h2, inv, mul]

private theorem inv_mul_finite_nonzero (b : WheelQ) {q : Rat} (hq : q ≠ 0) :
    inv (b * .fin q) = inv b * inv (.fin q) := by
  cases b with
  | fin p =>
    by_cases hp : p = 0
    · subst hp
      show inv (.fin (0 * q)) = mul .inf (if q = 0 then .inf else .fin q⁻¹)
      rw [Rat.zero_mul]
      simp [inv, mul, hq, rat_inv_ne_zero hq]
    · have hpq : p * q ≠ 0 := by
        intro h
        cases (rat_mul_eq_zero_iff p q).mp h with
        | inl h1 => exact hp h1
        | inr h2 => exact hq h2
      have hinv_prod : (p * q)⁻¹ = p⁻¹ * q⁻¹ := by
        have h1 : (p * q) * (p⁻¹ * q⁻¹) = 1 := by
          calc (p * q) * (p⁻¹ * q⁻¹)
              = (p * p⁻¹) * (q * q⁻¹) := by
                rw [Rat.mul_assoc, ← Rat.mul_assoc q p⁻¹ q⁻¹, Rat.mul_comm q p⁻¹,
                    Rat.mul_assoc p⁻¹ q q⁻¹, ← Rat.mul_assoc]
            _ = 1 * 1 := by rw [Rat.mul_inv_cancel p hp, Rat.mul_inv_cancel q hq]
            _ = 1 := Rat.one_mul 1
        have h2 : (p * q)⁻¹ * ((p * q) * (p⁻¹ * q⁻¹)) = (p * q)⁻¹ * 1 :=
          congrArg ((p * q)⁻¹ * ·) h1
        rw [← Rat.mul_assoc, Rat.inv_mul_cancel (p * q) hpq, Rat.one_mul, Rat.mul_one] at h2
        exact h2.symm
      show (if p * q = 0 then WheelQ.inf else .fin (p * q)⁻¹) =
           mul (if p = 0 then .inf else .fin p⁻¹) (if q = 0 then .inf else .fin q⁻¹)
      simp [hp, hq, hpq, mul, hinv_prod]
  | inf =>
    show inv (if q = 0 then .bot else .inf) = mul (.fin 0) (if q = 0 then .inf else .fin q⁻¹)
    simp [hq, inv, mul, Rat.zero_mul]
  | bot =>
    show WheelQ.bot = mul .bot (if q = 0 then .inf else .fin q⁻¹)
    rfl

theorem mul_div_mul_cancel_finite_nonzero (a b : WheelQ) {q : Rat} (hq : q ≠ 0) :
    (a * embed q) / (b * embed q) = a / b := by
  change (a * embed q) * inv (b * embed q) = a * inv b
  rw [inv_mul_finite_nonzero b hq]
  calc (a * embed q) * (inv b * inv (embed q))
      = (a * inv b) * (embed q * inv (embed q)) := by
        rw [mul_assoc, ← mul_assoc (embed q) (inv b) (inv (embed q)),
            mul_comm (embed q) (inv b), mul_assoc (inv b) (embed q) (inv (embed q)),
            ← mul_assoc]
    _ = (a * inv b) * 1 := by rw [mul_inv_finite_nonzero hq]
    _ = a * inv b := mul_one _

theorem wheel_mul_div_mul_cancel (a b c : WheelQ) :
    (a * c) / (b * c) = a / b + 0 * c + 0 * inv c := by
  cases c with
  | fin q =>
    by_cases hq : q = 0
    · subst hq
      change mul (mul a (.fin 0)) (inv (mul b (.fin 0))) =
             add (add (a / b) (.fin (0 * 0))) .bot
      rw [add_bot_right]
      cases a with
      | fin r =>
        show mul (.fin (r * 0)) (inv (mul b (.fin 0))) = .bot
        rw [Rat.mul_zero]
        cases b with
        | fin s =>
          show mul (.fin 0) (inv (.fin (s * 0))) = .bot
          rw [Rat.mul_zero]; decide
        | inf => decide
        | bot => rfl
      | inf =>
        show mul .bot (inv (mul b (.fin 0))) = .bot
        rfl
      | bot => rfl
    · have h0c : (0 : WheelQ) * .fin q = 0 := by
        show WheelQ.fin (0 * q) = WheelQ.fin 0; rw [Rat.zero_mul]
      have h0i : (0 : WheelQ) * inv (.fin q) = 0 := by
        show mul (.fin 0) (if q = 0 then .inf else .fin q⁻¹) = .fin 0
        simp [hq, mul, Rat.zero_mul]
      rw [mul_div_mul_cancel_finite_nonzero a b hq, h0c, h0i, add_zero, add_zero]
  | inf =>
    change mul (mul a .inf) (inv (mul b .inf)) = add (add (a / b) .bot) (.fin (0 * 0))
    rw [add_bot_right]
    cases a with
    | fin r =>
      by_cases hr : r = 0
      · subst hr; rfl
      · cases b with
        | fin s =>
          by_cases hs : s = 0
          · subst hs; simp [hr, mul, inv, add]
          · simp [hr, hs, mul, inv, add]
        | inf => simp [hr, mul, inv, add]
        | bot => simp [hr, mul, inv, add]
    | inf =>
      cases b with
      | fin s =>
        by_cases hs : s = 0
        · subst hs; simp [mul, inv, add]
        · simp [hs, mul, inv, add]
      | inf => decide
      | bot => rfl
    | bot => rfl
  | bot =>
    change mul (mul a .bot) (inv (mul b .bot)) = add (add (a / b) .bot) .bot
    rw [add_bot_right]
    cases a <;> cases b <;> rfl

-- Stage 3: Verified calculation chains (both direct computation and theorem-based rewriting)

theorem chain_div_zero_and_add_decide :
    (embed 5 / 0) + embed 3 = WheelQ.inf := by decide

theorem chain_div_zero_and_add_rw :
    (embed 5 / 0) + embed 3 = WheelQ.inf := by
  rw [div_zero_nonzero (by decide : (5 : Rat) ≠ 0)]
  rfl

theorem chain_zero_over_zero_absorbs :
    ((0 : WheelQ) / 0) * embed 7 + embed 2 = WheelQ.bot := by decide

theorem chain_double_inv_zero_decide :
    inv (inv (0 : WheelQ)) = 0 := by decide

theorem chain_double_inv_zero_rw :
    inv (inv (0 : WheelQ)) = 0 := inv_inv 0

theorem chain_valid_cancel_rw :
    (embed 3 * embed 4) / (embed 5 * embed 4) = embed (3 / 5) := by
  rw [mul_div_mul_cancel_finite_nonzero (embed 3) (embed 5) (by decide : (4 : Rat) ≠ 0)]
  exact embed_div_eq (by decide : (5 : Rat) ≠ 0)

theorem chain_invalid_cancel_zero :
    (embed 3 * 0) / (embed 5 * 0) = WheelQ.bot := by
  change mul (.fin ((3 : Rat) * 0)) (inv (.fin ((5 : Rat) * 0))) = .bot
  rw [Rat.mul_zero, Rat.mul_zero]
  decide

theorem chain_order_discrepancy_illegal_cancel :
    ((embed 1 / 0) * 0) ≠ embed 1 ∧ (embed 1 / 0) * 0 = WheelQ.bot := by
  decide

theorem chain_order_discrepancy_distrib :
    (embed 2 + embed (-2)) * (embed 1 / 0) = WheelQ.bot ∧
    (embed 2 * (embed 1 / 0)) + (embed (-2) * (embed 1 / 0)) = WheelQ.bot ∧
    (embed 2 + embed 3) * (embed 1 / 0) = WheelQ.inf ∧
    (embed 2 * (embed 1 / 0)) + (embed 3 * (embed 1 / 0)) = WheelQ.bot := by
  have h0 : (embed 1 / (0 : WheelQ)) = WheelQ.inf := div_zero_nonzero (by decide : (1 : Rat) ≠ 0)
  rw [h0]
  have h2m2 : (2 : Rat) + (-2) = 0 := by grind
  have h23 : (2 : Rat) + 3 ≠ 0 := by grind
  have h2 : (2 : Rat) ≠ 0 := by decide
  have hm2 : (-2 : Rat) ≠ 0 := by decide
  have h3 : (3 : Rat) ≠ 0 := by decide
  refine ⟨?_, ?_, ?_, ?_⟩
  · change (if (2 : Rat) + (-2) = 0 then WheelQ.bot else WheelQ.inf) = .bot
    simp [h2m2]
  · change add (if (2 : Rat) = 0 then WheelQ.bot else WheelQ.inf)
               (if (-2 : Rat) = 0 then WheelQ.bot else WheelQ.inf) = .bot
    simp [h2, hm2, add]
  · change (if (2 : Rat) + 3 = 0 then WheelQ.bot else WheelQ.inf) = .inf
    simp [h23]
  · change add (if (2 : Rat) = 0 then WheelQ.bot else WheelQ.inf)
               (if (3 : Rat) = 0 then WheelQ.bot else WheelQ.inf) = .bot
    simp [h2, h3, add]

end WheelQ
end Bauhuette
