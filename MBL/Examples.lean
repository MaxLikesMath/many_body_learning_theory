import MBL.Leading

/-! Kernel-checked examples distinguishing reachability from actual response. -/
noncomputable section
namespace MBL.Examples
def a : Cube 2 := fun i => if i = 0 then 1 else 0
def b : Cube 2 := fun i => if i = 1 then 1 else 0
def unitJ {n : ℕ} : Cube n → ℝ := fun _ => 1
def fields : Finset (Cube 2) := {a,b}
def direct : Finset (Cube 2) := {a+b}

theorem reached : Reach fields 2 (a+b) := by
  exact ⟨[a,b], by simp, by simp [fields], by simp⟩

theorem not_one : ¬ Reach fields 1 (a+b) := by
  rintro ⟨l,hl,he,h⟩
  match l with
  | [] => exact (by decide : (0 : Cube 2) ≠ a+b) h
  | [x] =>
    have hx := he x (by simp)
    simp [fields] at hx
    rcases hx with rfl|rfl <;> simp (config := {decide := true}) at h
  | _::_::_ => simp at hl

theorem cancellation :
    iteratedDeriv 2 (fun t => C (gibbs fields unitJ t) a b) 0 = 0 := by
  rw [leading_derivative]
  · simp (config := {decide := true}) [connected, walks, unitJ, fields, Finset.sum_insert]
  · intro i hi
    have h : i=0 ∨ i=1 := by omega
    rcases h with rfl|rfl <;>
      simp (config := {decide := true}) [connected, walks, unitJ, fields, Finset.sum_insert]

theorem direct_first :
    iteratedDeriv 1 (fun t => C (gibbs direct unitJ t) a b) 0 = -1 := by
  rw [leading_derivative]
  · have h : (Fintype.card (Cube 2) : ℝ)^2 ≠ 0 := by positivity
    simp (config := {decide := true}) [connected, walks, unitJ, direct, xor_self, neg_div, h]
  · intro i hi
    rw [show i=0 by omega]
    simp (config := {decide := true}) [connected, walks]

def x : Cube 3 := fun i => if i = 0 then 1 else 0
def y : Cube 3 := fun i => if i = 1 then 1 else 0
def z : Cube 3 := fun i => if i = 2 then 1 else 0
def chain : Finset (Cube 3) := {x+y,y+z}

theorem mediated_second :
    iteratedDeriv 2 (fun t => C (gibbs chain unitJ t) x z) 0 = 2 := by
  rw [leading_derivative]
  · rw [div_eq_iff (by positivity)]
    simp (config := {decide := true}) [connected, walks, unitJ, chain, Finset.sum_insert]
    ring
  · intro i hi
    have h : i=0 ∨ i=1 := by omega
    rcases h with rfl|rfl <;>
      simp (config := {decide := true}) [connected, walks, unitJ, chain, Finset.sum_insert]
end MBL.Examples
