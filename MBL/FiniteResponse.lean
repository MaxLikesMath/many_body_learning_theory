import MBL.OrbitalGraph
import MBL.Clocked

/-! The finite interpreter, its data kernel and its source susceptibility.
Program, data and state bases can all be chosen independently. -/
noncomputable section
namespace MBL.Orbital
open scoped Matrix
variable {X I : Type} [Fintype X] [Fintype I] [DecidableEq I] (B : Orbital X I)

def bilinear (w : X → ℝ) (r q : I → ℝ) :=
  ∑ a, ∑ b, r a * q b * B.covariance w a b

theorem cov_expand (w : X → ℝ) (r : I → ℝ) (g : X → ℝ) :
    cov w (B.expand r) g = ∑ a, r a * cov w (B.φ a) g := by
  unfold cov avg expand
  simp only [Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm, Finset.sum_comm (f := fun v a => w v * (r a * B.φ a v))]
  rw [Finset.sum_div, Finset.sum_div, Finset.sum_mul, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro a _
  simp_rw [show ∀ v, w v * (r a * B.φ a v * g v) = r a * (w v * (B.φ a v * g v))
      from fun v => by ring,
    show ∀ v, w v * (r a * B.φ a v) = r a * (w v * B.φ a v) from fun v => by ring,
    ← Finset.mul_sum]
  ring

theorem cov_bilinear (w : X → ℝ) (r q : I → ℝ) :
    cov w (B.expand r) (B.expand q) = B.bilinear w r q := by
  rw [cov_expand]
  apply Finset.sum_congr rfl
  intro a _
  rw [cov_swap, cov_expand, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro b _
  rw [cov_swap, mul_assoc]
  rfl

theorem push (w f g : X → ℝ) : cov w f g = B.bilinear w (B.coef f) (B.coef g) := by
  rw [← cov_bilinear, reconstruct, reconstruct]

theorem entry {K L : Type} (w : X → ℝ) (P : Matrix K I ℝ) (W : Matrix L I ℝ)
    (i : K) (j : L) :
    (P * B.covariance w * Wᵀ) i j = B.bilinear w (P i) (W j) := by
  simp only [Matrix.mul_apply, Finset.sum_mul, Matrix.transpose_apply, bilinear]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro a _
  apply Finset.sum_congr rfl
  intro b _
  ring

def Apart (P : I → I → Prop) (r q : I → ℝ) :=
  ∀ a b, r a ≠ 0 → q b ≠ 0 → ¬ P a b

theorem separated (h : X → ℝ) (t : ℝ) {r q : I → ℝ}
    (hs : Apart (Linked (B.op h)) r q) :
    B.bilinear (B.weight h t) r q = 0 := by
  apply Finset.sum_eq_zero
  intro a _
  apply Finset.sum_eq_zero
  intro b _
  by_cases hr : r a = 0
  · simp [hr]
  by_cases hq : q b = 0
  · simp [hq]
  rw [B.selection_rule h t (hs a b hr hq), mul_zero]

theorem distance (h : X → ℝ) {r q : I → ℝ} {k : ℕ}
    (hs : Apart (Within (B.op h) k) r q) :
    iteratedDeriv k (fun t => B.bilinear (B.weight h t) r q) 0 = 0 := by
  let f := fun a b t => r a * q b * B.covariance (B.weight h t) a b
  have sf (a b) : Smooth (f a b) := contDiff_const.mul (B.covariance_smooth h a b)
  apply jet_sum (u := fun a t => ∑ b, f a b t) (fun a _ => ContDiff.sum (fun b _ => sf a b))
  intro a _
  apply jet_sum (u := f a) (fun b _ => sf a b)
  intro b _
  have hz : iteratedDeriv k (fun _ : ℝ => (0:ℝ)) 0 = 0 :=
    jet_sum (S := (∅ : Finset ℕ)) (u := fun _ _ => (0:ℝ)) (by simp) (by simp)
  by_cases hr : r a = 0
  · simp [f,hr,hz]
  by_cases hq : q b = 0
  · simp [f,hq,hz]
  exact jet_const _ (B.covariance_smooth h a b) (B.covariance_distance h (hs a b hr hq))

variable {D K Y P : Type} [Fintype D] [DecidableEq K] [Fintype Y] [DecidableEq P]
  (data : Orbital D K) (state : Orbital Y P)

def readout (U : X → D → ℝ) (k : K) (v : X) := data.coef (U v) k
def G (U : X → D → ℝ) : Matrix K I ℝ := Matrix.of fun k => B.coef (data.readout U k)
def hidden (S : X → D → Y) (γ : P) (k : K) (v : X) :=
  data.coef (state.φ γ ∘ S v) k
def T (S : X → D → Y) (γ : P) : Matrix K I ℝ :=
  Matrix.of fun k => B.coef (data.hidden state S γ k)

theorem interpreter [Fintype K] (U : X → D → ℝ) (v : X) (x : D) :
    ∑ k, (∑ a, B.G data U k a * B.φ a v) * data.φ k x = U v x := by
  change data.expand (fun k => B.expand (B.coef (data.readout U k)) v) x = U v x
  simp_rw [reconstruct]
  exact congrFun (data.reconstruct (U v)) x

theorem kernel (w : X → ℝ) (U : X → D → ℝ) :
    (Matrix.of fun i j => cov w (data.readout U i) (data.readout U j)) =
      B.G data U * B.covariance w * (B.G data U)ᵀ := by
  ext i j
  rw [entry]
  exact B.push _ _ _

theorem susceptibility (w : X → ℝ) (hw : mass w ≠ 0) (U : X → D → ℝ)
    (S : X → D → Y) (γ : P) (i j : K) :
    HasDerivAt (fun x => avg (tilt w (data.readout U j) x) (data.hidden state S γ i))
      ((B.T data state S γ * B.covariance w * (B.G data U)ᵀ) i j) 0 := by
  rw [entry]
  have he := tilt_deriv w (data.hidden state S γ i) (data.readout U j) hw
  rw [B.push] at he
  exact he

theorem no_response (h : X → ℝ) (t : ℝ) (U : X → D → ℝ)
    (S : X → D → Y) (γ : P) (i j : K)
    (hs : Apart (Linked (B.op h)) (B.T data state S γ i) (B.G data U j)) :
    HasDerivAt (fun x => avg (tilt (B.weight h t) (data.readout U j) x)
      (data.hidden state S γ i)) 0 0 := by
  have hd := B.susceptibility data state _ (B.Z_pos h t).ne' U S γ i j
  rwa [entry, B.separated h t hs] at hd

theorem mixed_distance (h : X → ℝ) (U : X → D → ℝ)
    (S : X → D → Y) (γ : P) (i j : K) (k : ℕ)
    (hs : Apart (Within (B.op h) k) (B.T data state S γ i) (B.G data U j)) :
    iteratedDeriv k (fun t => deriv (fun x => avg
      (tilt (B.weight h t) (data.readout U j) x) (data.hidden state S γ i)) 0) 0 = 0 := by
  simp_rw [fun t => (B.susceptibility data state _ (B.Z_pos h t).ne' U S γ i j).deriv, entry]
  exact B.distance h hs

theorem depth [Fintype K] {w : X → ℝ} {L : ℕ} (U : X → D → ℝ)
    (c : Clock w (fun v k => data.readout U k v) L)
    (hw : ∀ v, 0 ≤ w v) (hm : 0 < mass w) (p : K → ℝ) :
    let q := fun y : K → ℝ => ∑ k, p k * y k
    let u := (B.G data U)ᵀ *ᵥ p
    (∀ i < L, 0 ≤ c.increment q i) ∧
      (∑ i ∈ Finset.range L, c.increment q i) = B.bilinear w u u := by
  intro q u
  obtain ⟨hi,hs⟩ := c.decomposition hw hm q
  refine ⟨hi,hs.trans ?_⟩
  have e : B.coef (fun v => ∑ k, p k * data.readout U k v) = u := by
    funext a
    simp only [u, G, Matrix.mulVec, Matrix.dotProduct, Matrix.transpose_apply, Matrix.of_apply,
      coef, Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro k _
    apply Finset.sum_congr rfl
    intro v _
    ring
  change cov w (fun v => ∑ k, p k * data.readout U k v)
    (fun v => ∑ k, p k * data.readout U k v) = _
  rw [B.push, e]
end MBL.Orbital
