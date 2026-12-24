import MBL.Orbitals
import Mathlib.Analysis.Calculus.Deriv.Inv

/-! Input and state modes, covariance contractions and the exact source derivative.
Weights are unnormalized. Probabilistic readings require nonnegative weights
of positive total mass. The algebraic identities need even less. -/
noncomputable section
namespace MBL
variable {n d s : ℕ} {Ω : Type} [Fintype Ω]

def mass (w : Ω → ℝ) := ∑ v, w v
def avg (w f : Ω → ℝ) := (∑ v, w v * f v) / mass w
def cov (w f g : Ω → ℝ) := avg w (fun v => f v * g v) - avg w f * avg w g

def output (U : Cube n → Cube d → ℝ) (k : Cube d) (v : Cube n) :=
  coeff (U v) k
def G (U : Cube n → Cube d → ℝ) (k : Cube d) := coeff (output U k)
def stateMode (S : Cube n → Cube d → Cube s) (γ : Cube s) (k : Cube d) :=
  output (fun v x => χ γ (S v x)) k
def T (S : Cube n → Cube d → Cube s) (γ : Cube s) (k : Cube d) :=
  coeff (stateMode S γ k)

theorem interpreter (U : Cube n → Cube d → ℝ) (v : Cube n) (x : Cube d) :
    (∑ k, (∑ a, G U k a * χ a v) * χ k x) = U v x := by
  change synth (fun k => synth (coeff (output U k)) v) x = U v x
  simp_rw [reconstruct]
  exact reconstruct (U v) x

def C (w : Cube n → ℝ) (a b : Cube n) := cov w (χ a) (χ b)
def contract (w r q : Cube n → ℝ) :=
  ∑ a, ∑ b, r a * q b * C w a b

theorem cov_swap (w f g : Ω → ℝ) : cov w f g = cov w g f := by
  unfold cov
  simp only [mul_comm]

theorem cov_expand (w r g : Cube n → ℝ) :
    cov w (synth r) g = ∑ a, r a * cov w (χ a) g := by
  unfold cov avg synth
  simp only [Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm, Finset.sum_comm (f := fun v a => w v * (r a * χ a v))]
  rw [Finset.sum_div, Finset.sum_div, Finset.sum_mul, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro a _
  simp_rw [show ∀ v, w v * (r a * χ a v * g v) = r a * (w v * (χ a v * g v)) from fun v => by ring,
    show ∀ v, w v * (r a * χ a v) = r a * (w v * χ a v) from fun v => by ring, ← Finset.mul_sum]
  ring

theorem cov_contract (w r q : Cube n → ℝ) :
    cov w (synth r) (synth q) = contract w r q := by
  rw [cov_expand]
  apply Finset.sum_congr rfl
  intro a _
  rw [cov_swap, cov_expand, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro b _
  rw [cov_swap, mul_assoc]
  rfl

theorem push_cov (w f g : Cube n → ℝ) :
    cov w f g = contract w (coeff f) (coeff g) := by
  rw [← cov_contract, show synth (coeff f) = f from funext (reconstruct f),
    show synth (coeff g) = g from funext (reconstruct g)]

theorem kernel (w : Cube n → ℝ) (U : Cube n → Cube d → ℝ) (k l : Cube d) :
    cov w (output U k) (output U l) = contract w (G U k) (G U l) :=
  push_cov _ _ _

def tilt (w g : Ω → ℝ) (h : ℝ) (v : Ω) := w v * Real.exp (h * g v)

theorem tilt_deriv (w f g : Ω → ℝ) (hw : mass w ≠ 0) :
    HasDerivAt (fun h => avg (tilt w g h) f) (cov w f g) 0 := by
  have h (v : Ω) : HasDerivAt (fun t => tilt w g t v) (w v * g v) 0 := by
    simpa [tilt] using ((((hasDerivAt_id' (0:ℝ)).mul_const (g v)).exp).const_mul (w v))
  have h1 : HasDerivAt (fun t => ∑ v, tilt w g t v * f v)
      (∑ v, w v * g v * f v) 0 :=
    HasDerivAt.sum (fun v _ => (h v).mul_const (f v))
  have h2 : HasDerivAt (fun t => ∑ v, tilt w g t v) (∑ v, w v * g v) 0 :=
    HasDerivAt.sum (fun v _ => h v)
  have he : tilt w g 0 = w := by funext v; simp [tilt]
  have hd := h1.div h2 (by rw [he]; exact hw)
  rw [he] at hd
  unfold cov avg mass
  unfold mass at hw
  convert hd using 1
  simp_rw [show ∀ v, w v * g v * f v = w v * (f v * g v) from fun v => by ring]
  field_simp
  ring

theorem susceptibility (w : Cube n → ℝ) (hw : mass w ≠ 0)
    (S : Cube n → Cube d → Cube s) (γ : Cube s) (k l : Cube d)
    (U : Cube n → Cube d → ℝ) :
    HasDerivAt (fun h => avg (tilt w (output U l) h) (stateMode S γ k))
      (contract w (T S γ k) (G U l)) 0 := by
  rw [show contract w (T S γ k) (G U l) = cov w (stateMode S γ k) (output U l)
    from (push_cov _ _ _).symm]
  exact tilt_deriv _ _ _ hw
end MBL
