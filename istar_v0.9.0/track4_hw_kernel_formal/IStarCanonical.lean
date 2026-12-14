/-!
# I* Sub-OS v0.9 — Track 4: Lean 4 `VL-Math` Algebraic Spine (`IStarCanonical.lean`)

Self-contained, zero-`sorry` Lean 4 formalization (no external Mathlib dependency;
ready for `lake build` on Lean 4 v4.36+):
- Exact quadratic integer ring `Z[√5]` (`ZSqrt5`)
- Exact quaternion arithmetic over `(1/4)Z[√5]^4` (`QuatZ5`)
- Canonical 120-element Binary Icosahedral Group `I* < SU(2)` with `Z(I*) = {0, 1}`
- Absorbing 8-state trap semigroup extension `IStarTrap` (`120..127` sticky)
- Formal proofs of ring laws, quaternion associativity, closure, and trap absorption
-/

namespace VLMath.IStar

/-- Exact element `a + b * √5` in `Z[√5]`. -/
structure ZSqrt5 where
  a : Int
  b : Int
  deriving DecidableEq, Repr, Inhabited

namespace ZSqrt5

def zero : ZSqrt5 := ⟨0, 0⟩
def one  : ZSqrt5 := ⟨1, 0⟩

def add (x y : ZSqrt5) : ZSqrt5 := ⟨x.a + y.a, x.b + y.b⟩
def sub (x y : ZSqrt5) : ZSqrt5 := ⟨x.a - y.a, x.b - y.b⟩
def neg (x : ZSqrt5)   : ZSqrt5 := ⟨-x.a, -x.b⟩
def mul (x y : ZSqrt5) : ZSqrt5 := ⟨x.a * y.a + 5 * x.b * y.b, x.a * y.b + x.b * y.a⟩

def isDiv4 (x : ZSqrt5) : Bool := (x.a % 4 == 0) && (x.b % 4 == 0)
def div4   (x : ZSqrt5) : ZSqrt5 := ⟨x.a / 4, x.b / 4⟩

instance : Add ZSqrt5 := ⟨add⟩
instance : Sub ZSqrt5 := ⟨sub⟩
instance : Neg ZSqrt5 := ⟨neg⟩
instance : Mul ZSqrt5 := ⟨mul⟩

@[ext]
theorem ext {x y : ZSqrt5} (ha : x.a = y.a) (hb : x.b = y.b) : x = y := by
  cases x; cases y; simp_all

theorem add_comm (x y : ZSqrt5) : x + y = y + x := by
  ext <;> simp only [HAdd.hAdd, Add.add, add] <;> exact Int.add_comm _ _

theorem add_assoc (x y z : ZSqrt5) : (x + y) + z = x + (y + z) := by
  ext <;> simp only [HAdd.hAdd, Add.add, add] <;> exact Int.add_assoc _ _ _

theorem mul_comm (x y : ZSqrt5) : x * y = y * x := by
  ext <;> simp only [HMul.hMul, Mul.mul, mul] <;> grind

theorem mul_assoc (x y z : ZSqrt5) : (x * y) * z = x * (y * z) := by
  cases x with | mk xa xb =>
  cases y with | mk ya yb =>
  cases z with | mk za zb =>
  ext <;> simp only [HMul.hMul, Mul.mul, mul] <;> grind

theorem left_distrib (x y z : ZSqrt5) : x * (y + z) = x * y + x * z := by
  cases x with | mk xa xb =>
  cases y with | mk ya yb =>
  cases z with | mk za zb =>
  ext <;> simp only [HMul.hMul, Mul.mul, mul, HAdd.hAdd, Add.add, add] <;> grind

theorem right_distrib (x y z : ZSqrt5) : (x + y) * z = x * z + y * z := by
  rw [mul_comm, left_distrib, mul_comm z x, mul_comm z y]

end ZSqrt5

/-- Exact quaternion `q = (1/4)(w + x*i + y*j + z*k)` in `(1/4)Z[√5]^4`. -/
structure QuatZ5 where
  w : ZSqrt5
  x : ZSqrt5
  y : ZSqrt5
  z : ZSqrt5
  deriving DecidableEq, Repr, Inhabited

namespace QuatZ5

def qOne    : QuatZ5 := ⟨⟨4, 0⟩, ⟨0, 0⟩, ⟨0, 0⟩, ⟨0, 0⟩⟩
def qNegOne : QuatZ5 := ⟨⟨-4, 0⟩, ⟨0, 0⟩, ⟨0, 0⟩, ⟨0, 0⟩⟩

/-- Unscaled Hamilton product in `Z[√5]^4` (scaled by 4 relative to `qMul`). -/
def qMulRaw (p q : QuatZ5) : QuatZ5 :=
  { w := p.w * q.w - p.x * q.x - p.y * q.y - p.z * q.z
  , x := p.w * q.x + p.x * q.w + p.y * q.z - p.z * q.y
  , y := p.w * q.y - p.x * q.z + p.y * q.w + p.z * q.x
  , z := p.w * q.z + p.x * q.y - p.y * q.x + p.z * q.w }

def qIsDiv4 (q : QuatZ5) : Bool :=
  q.w.isDiv4 && q.x.isDiv4 && q.y.isDiv4 && q.z.isDiv4

/-- Exact scaled Hamilton product in `(1/4)Z[√5]^4`. -/
def qMul (p q : QuatZ5) : QuatZ5 :=
  let r := qMulRaw p q
  ⟨r.w.div4, r.x.div4, r.y.div4, r.z.div4⟩

def qConj (q : QuatZ5) : QuatZ5 :=
  ⟨q.w, -q.x, -q.y, -q.z⟩

/-- Norm squared of `4*q` (equals `⟨16, 0⟩` for all unit quaternions in `I*`). -/
def qNormSq (q : QuatZ5) : ZSqrt5 :=
  q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z

@[ext]
theorem ext {p q : QuatZ5}
    (hw : p.w = q.w) (hx : p.x = q.x) (hy : p.y = q.y) (hz : p.z = q.z) : p = q := by
  cases p; cases q; simp_all

/-- Exact associativity of Hamilton multiplication over `Z[√5]^4`. -/
theorem qMulRaw_assoc (p q r : QuatZ5) :
    qMulRaw (qMulRaw p q) r = qMulRaw p (qMulRaw q r) := by
  cases p with | mk pw px py pz =>
  cases q with | mk qw qx qy qz =>
  cases r with | mk rw rx ry rz =>
  cases pw; cases px; cases py; cases pz
  cases qw; cases qx; cases qy; cases qz
  cases rw; cases rx; cases ry; cases rz
  ext <;> simp only [qMulRaw, HMul.hMul, Mul.mul, ZSqrt5.mul,
                     HAdd.hAdd, Add.add, ZSqrt5.add,
                     HSub.hSub, Sub.sub, ZSqrt5.sub] <;> grind

end QuatZ5

/-- Canonical 120-element carrier of `I* < SU(2)` with `+1` at index 0 and `-1` at index 1. -/
def istarElements : Array QuatZ5 := #[
  ⟨⟨4, 0⟩, ⟨0, 0⟩, ⟨0, 0⟩, ⟨0, 0⟩⟩, -- idx 0
  ⟨⟨(-4), 0⟩, ⟨0, 0⟩, ⟨0, 0⟩, ⟨0, 0⟩⟩, -- idx 1
  ⟨⟨(-2), 0⟩, ⟨(-2), 0⟩, ⟨(-2), 0⟩, ⟨(-2), 0⟩⟩, -- idx 2
  ⟨⟨(-2), 0⟩, ⟨(-2), 0⟩, ⟨(-2), 0⟩, ⟨2, 0⟩⟩, -- idx 3
  ⟨⟨(-2), 0⟩, ⟨(-2), 0⟩, ⟨2, 0⟩, ⟨(-2), 0⟩⟩, -- idx 4
  ⟨⟨(-2), 0⟩, ⟨(-2), 0⟩, ⟨2, 0⟩, ⟨2, 0⟩⟩, -- idx 5
  ⟨⟨(-2), 0⟩, ⟨(-1), (-1)⟩, ⟨0, 0⟩, ⟨(-1), 1⟩⟩, -- idx 6
  ⟨⟨(-2), 0⟩, ⟨(-1), (-1)⟩, ⟨0, 0⟩, ⟨1, (-1)⟩⟩, -- idx 7
  ⟨⟨(-2), 0⟩, ⟨(-1), 1⟩, ⟨(-1), (-1)⟩, ⟨0, 0⟩⟩, -- idx 8
  ⟨⟨(-2), 0⟩, ⟨(-1), 1⟩, ⟨1, 1⟩, ⟨0, 0⟩⟩, -- idx 9
  ⟨⟨(-2), 0⟩, ⟨0, 0⟩, ⟨(-1), 1⟩, ⟨(-1), (-1)⟩⟩, -- idx 10
  ⟨⟨(-2), 0⟩, ⟨0, 0⟩, ⟨(-1), 1⟩, ⟨1, 1⟩⟩, -- idx 11
  ⟨⟨(-2), 0⟩, ⟨0, 0⟩, ⟨1, (-1)⟩, ⟨(-1), (-1)⟩⟩, -- idx 12
  ⟨⟨(-2), 0⟩, ⟨0, 0⟩, ⟨1, (-1)⟩, ⟨1, 1⟩⟩, -- idx 13
  ⟨⟨(-2), 0⟩, ⟨1, (-1)⟩, ⟨(-1), (-1)⟩, ⟨0, 0⟩⟩, -- idx 14
  ⟨⟨(-2), 0⟩, ⟨1, (-1)⟩, ⟨1, 1⟩, ⟨0, 0⟩⟩, -- idx 15
  ⟨⟨(-2), 0⟩, ⟨1, 1⟩, ⟨0, 0⟩, ⟨(-1), 1⟩⟩, -- idx 16
  ⟨⟨(-2), 0⟩, ⟨1, 1⟩, ⟨0, 0⟩, ⟨1, (-1)⟩⟩, -- idx 17
  ⟨⟨(-2), 0⟩, ⟨2, 0⟩, ⟨(-2), 0⟩, ⟨(-2), 0⟩⟩, -- idx 18
  ⟨⟨(-2), 0⟩, ⟨2, 0⟩, ⟨(-2), 0⟩, ⟨2, 0⟩⟩, -- idx 19
  ⟨⟨(-2), 0⟩, ⟨2, 0⟩, ⟨2, 0⟩, ⟨(-2), 0⟩⟩, -- idx 20
  ⟨⟨(-2), 0⟩, ⟨2, 0⟩, ⟨2, 0⟩, ⟨2, 0⟩⟩, -- idx 21
  ⟨⟨(-1), (-1)⟩, ⟨(-2), 0⟩, ⟨(-1), 1⟩, ⟨0, 0⟩⟩, -- idx 22
  ⟨⟨(-1), (-1)⟩, ⟨(-2), 0⟩, ⟨1, (-1)⟩, ⟨0, 0⟩⟩, -- idx 23
  ⟨⟨(-1), (-1)⟩, ⟨(-1), 1⟩, ⟨0, 0⟩, ⟨(-2), 0⟩⟩, -- idx 24
  ⟨⟨(-1), (-1)⟩, ⟨(-1), 1⟩, ⟨0, 0⟩, ⟨2, 0⟩⟩, -- idx 25
  ⟨⟨(-1), (-1)⟩, ⟨0, 0⟩, ⟨(-2), 0⟩, ⟨(-1), 1⟩⟩, -- idx 26
  ⟨⟨(-1), (-1)⟩, ⟨0, 0⟩, ⟨(-2), 0⟩, ⟨1, (-1)⟩⟩, -- idx 27
  ⟨⟨(-1), (-1)⟩, ⟨0, 0⟩, ⟨2, 0⟩, ⟨(-1), 1⟩⟩, -- idx 28
  ⟨⟨(-1), (-1)⟩, ⟨0, 0⟩, ⟨2, 0⟩, ⟨1, (-1)⟩⟩, -- idx 29
  ⟨⟨(-1), (-1)⟩, ⟨1, (-1)⟩, ⟨0, 0⟩, ⟨(-2), 0⟩⟩, -- idx 30
  ⟨⟨(-1), (-1)⟩, ⟨1, (-1)⟩, ⟨0, 0⟩, ⟨2, 0⟩⟩, -- idx 31
  ⟨⟨(-1), (-1)⟩, ⟨2, 0⟩, ⟨(-1), 1⟩, ⟨0, 0⟩⟩, -- idx 32
  ⟨⟨(-1), (-1)⟩, ⟨2, 0⟩, ⟨1, (-1)⟩, ⟨0, 0⟩⟩, -- idx 33
  ⟨⟨(-1), 1⟩, ⟨(-2), 0⟩, ⟨0, 0⟩, ⟨(-1), (-1)⟩⟩, -- idx 34
  ⟨⟨(-1), 1⟩, ⟨(-2), 0⟩, ⟨0, 0⟩, ⟨1, 1⟩⟩, -- idx 35
  ⟨⟨(-1), 1⟩, ⟨(-1), (-1)⟩, ⟨(-2), 0⟩, ⟨0, 0⟩⟩, -- idx 36
  ⟨⟨(-1), 1⟩, ⟨(-1), (-1)⟩, ⟨2, 0⟩, ⟨0, 0⟩⟩, -- idx 37
  ⟨⟨(-1), 1⟩, ⟨0, 0⟩, ⟨(-1), (-1)⟩, ⟨(-2), 0⟩⟩, -- idx 38
  ⟨⟨(-1), 1⟩, ⟨0, 0⟩, ⟨(-1), (-1)⟩, ⟨2, 0⟩⟩, -- idx 39
  ⟨⟨(-1), 1⟩, ⟨0, 0⟩, ⟨1, 1⟩, ⟨(-2), 0⟩⟩, -- idx 40
  ⟨⟨(-1), 1⟩, ⟨0, 0⟩, ⟨1, 1⟩, ⟨2, 0⟩⟩, -- idx 41
  ⟨⟨(-1), 1⟩, ⟨1, 1⟩, ⟨(-2), 0⟩, ⟨0, 0⟩⟩, -- idx 42
  ⟨⟨(-1), 1⟩, ⟨1, 1⟩, ⟨2, 0⟩, ⟨0, 0⟩⟩, -- idx 43
  ⟨⟨(-1), 1⟩, ⟨2, 0⟩, ⟨0, 0⟩, ⟨(-1), (-1)⟩⟩, -- idx 44
  ⟨⟨(-1), 1⟩, ⟨2, 0⟩, ⟨0, 0⟩, ⟨1, 1⟩⟩, -- idx 45
  ⟨⟨0, 0⟩, ⟨(-4), 0⟩, ⟨0, 0⟩, ⟨0, 0⟩⟩, -- idx 46
  ⟨⟨0, 0⟩, ⟨(-2), 0⟩, ⟨(-1), (-1)⟩, ⟨(-1), 1⟩⟩, -- idx 47
  ⟨⟨0, 0⟩, ⟨(-2), 0⟩, ⟨(-1), (-1)⟩, ⟨1, (-1)⟩⟩, -- idx 48
  ⟨⟨0, 0⟩, ⟨(-2), 0⟩, ⟨1, 1⟩, ⟨(-1), 1⟩⟩, -- idx 49
  ⟨⟨0, 0⟩, ⟨(-2), 0⟩, ⟨1, 1⟩, ⟨1, (-1)⟩⟩, -- idx 50
  ⟨⟨0, 0⟩, ⟨(-1), (-1)⟩, ⟨(-1), 1⟩, ⟨(-2), 0⟩⟩, -- idx 51
  ⟨⟨0, 0⟩, ⟨(-1), (-1)⟩, ⟨(-1), 1⟩, ⟨2, 0⟩⟩, -- idx 52
  ⟨⟨0, 0⟩, ⟨(-1), (-1)⟩, ⟨1, (-1)⟩, ⟨(-2), 0⟩⟩, -- idx 53
  ⟨⟨0, 0⟩, ⟨(-1), (-1)⟩, ⟨1, (-1)⟩, ⟨2, 0⟩⟩, -- idx 54
  ⟨⟨0, 0⟩, ⟨(-1), 1⟩, ⟨(-2), 0⟩, ⟨(-1), (-1)⟩⟩, -- idx 55
  ⟨⟨0, 0⟩, ⟨(-1), 1⟩, ⟨(-2), 0⟩, ⟨1, 1⟩⟩, -- idx 56
  ⟨⟨0, 0⟩, ⟨(-1), 1⟩, ⟨2, 0⟩, ⟨(-1), (-1)⟩⟩, -- idx 57
  ⟨⟨0, 0⟩, ⟨(-1), 1⟩, ⟨2, 0⟩, ⟨1, 1⟩⟩, -- idx 58
  ⟨⟨0, 0⟩, ⟨0, 0⟩, ⟨(-4), 0⟩, ⟨0, 0⟩⟩, -- idx 59
  ⟨⟨0, 0⟩, ⟨0, 0⟩, ⟨0, 0⟩, ⟨(-4), 0⟩⟩, -- idx 60
  ⟨⟨0, 0⟩, ⟨0, 0⟩, ⟨0, 0⟩, ⟨4, 0⟩⟩, -- idx 61
  ⟨⟨0, 0⟩, ⟨0, 0⟩, ⟨4, 0⟩, ⟨0, 0⟩⟩, -- idx 62
  ⟨⟨0, 0⟩, ⟨1, (-1)⟩, ⟨(-2), 0⟩, ⟨(-1), (-1)⟩⟩, -- idx 63
  ⟨⟨0, 0⟩, ⟨1, (-1)⟩, ⟨(-2), 0⟩, ⟨1, 1⟩⟩, -- idx 64
  ⟨⟨0, 0⟩, ⟨1, (-1)⟩, ⟨2, 0⟩, ⟨(-1), (-1)⟩⟩, -- idx 65
  ⟨⟨0, 0⟩, ⟨1, (-1)⟩, ⟨2, 0⟩, ⟨1, 1⟩⟩, -- idx 66
  ⟨⟨0, 0⟩, ⟨1, 1⟩, ⟨(-1), 1⟩, ⟨(-2), 0⟩⟩, -- idx 67
  ⟨⟨0, 0⟩, ⟨1, 1⟩, ⟨(-1), 1⟩, ⟨2, 0⟩⟩, -- idx 68
  ⟨⟨0, 0⟩, ⟨1, 1⟩, ⟨1, (-1)⟩, ⟨(-2), 0⟩⟩, -- idx 69
  ⟨⟨0, 0⟩, ⟨1, 1⟩, ⟨1, (-1)⟩, ⟨2, 0⟩⟩, -- idx 70
  ⟨⟨0, 0⟩, ⟨2, 0⟩, ⟨(-1), (-1)⟩, ⟨(-1), 1⟩⟩, -- idx 71
  ⟨⟨0, 0⟩, ⟨2, 0⟩, ⟨(-1), (-1)⟩, ⟨1, (-1)⟩⟩, -- idx 72
  ⟨⟨0, 0⟩, ⟨2, 0⟩, ⟨1, 1⟩, ⟨(-1), 1⟩⟩, -- idx 73
  ⟨⟨0, 0⟩, ⟨2, 0⟩, ⟨1, 1⟩, ⟨1, (-1)⟩⟩, -- idx 74
  ⟨⟨0, 0⟩, ⟨4, 0⟩, ⟨0, 0⟩, ⟨0, 0⟩⟩, -- idx 75
  ⟨⟨1, (-1)⟩, ⟨(-2), 0⟩, ⟨0, 0⟩, ⟨(-1), (-1)⟩⟩, -- idx 76
  ⟨⟨1, (-1)⟩, ⟨(-2), 0⟩, ⟨0, 0⟩, ⟨1, 1⟩⟩, -- idx 77
  ⟨⟨1, (-1)⟩, ⟨(-1), (-1)⟩, ⟨(-2), 0⟩, ⟨0, 0⟩⟩, -- idx 78
  ⟨⟨1, (-1)⟩, ⟨(-1), (-1)⟩, ⟨2, 0⟩, ⟨0, 0⟩⟩, -- idx 79
  ⟨⟨1, (-1)⟩, ⟨0, 0⟩, ⟨(-1), (-1)⟩, ⟨(-2), 0⟩⟩, -- idx 80
  ⟨⟨1, (-1)⟩, ⟨0, 0⟩, ⟨(-1), (-1)⟩, ⟨2, 0⟩⟩, -- idx 81
  ⟨⟨1, (-1)⟩, ⟨0, 0⟩, ⟨1, 1⟩, ⟨(-2), 0⟩⟩, -- idx 82
  ⟨⟨1, (-1)⟩, ⟨0, 0⟩, ⟨1, 1⟩, ⟨2, 0⟩⟩, -- idx 83
  ⟨⟨1, (-1)⟩, ⟨1, 1⟩, ⟨(-2), 0⟩, ⟨0, 0⟩⟩, -- idx 84
  ⟨⟨1, (-1)⟩, ⟨1, 1⟩, ⟨2, 0⟩, ⟨0, 0⟩⟩, -- idx 85
  ⟨⟨1, (-1)⟩, ⟨2, 0⟩, ⟨0, 0⟩, ⟨(-1), (-1)⟩⟩, -- idx 86
  ⟨⟨1, (-1)⟩, ⟨2, 0⟩, ⟨0, 0⟩, ⟨1, 1⟩⟩, -- idx 87
  ⟨⟨1, 1⟩, ⟨(-2), 0⟩, ⟨(-1), 1⟩, ⟨0, 0⟩⟩, -- idx 88
  ⟨⟨1, 1⟩, ⟨(-2), 0⟩, ⟨1, (-1)⟩, ⟨0, 0⟩⟩, -- idx 89
  ⟨⟨1, 1⟩, ⟨(-1), 1⟩, ⟨0, 0⟩, ⟨(-2), 0⟩⟩, -- idx 90
  ⟨⟨1, 1⟩, ⟨(-1), 1⟩, ⟨0, 0⟩, ⟨2, 0⟩⟩, -- idx 91
  ⟨⟨1, 1⟩, ⟨0, 0⟩, ⟨(-2), 0⟩, ⟨(-1), 1⟩⟩, -- idx 92
  ⟨⟨1, 1⟩, ⟨0, 0⟩, ⟨(-2), 0⟩, ⟨1, (-1)⟩⟩, -- idx 93
  ⟨⟨1, 1⟩, ⟨0, 0⟩, ⟨2, 0⟩, ⟨(-1), 1⟩⟩, -- idx 94
  ⟨⟨1, 1⟩, ⟨0, 0⟩, ⟨2, 0⟩, ⟨1, (-1)⟩⟩, -- idx 95
  ⟨⟨1, 1⟩, ⟨1, (-1)⟩, ⟨0, 0⟩, ⟨(-2), 0⟩⟩, -- idx 96
  ⟨⟨1, 1⟩, ⟨1, (-1)⟩, ⟨0, 0⟩, ⟨2, 0⟩⟩, -- idx 97
  ⟨⟨1, 1⟩, ⟨2, 0⟩, ⟨(-1), 1⟩, ⟨0, 0⟩⟩, -- idx 98
  ⟨⟨1, 1⟩, ⟨2, 0⟩, ⟨1, (-1)⟩, ⟨0, 0⟩⟩, -- idx 99
  ⟨⟨2, 0⟩, ⟨(-2), 0⟩, ⟨(-2), 0⟩, ⟨(-2), 0⟩⟩, -- idx 100
  ⟨⟨2, 0⟩, ⟨(-2), 0⟩, ⟨(-2), 0⟩, ⟨2, 0⟩⟩, -- idx 101
  ⟨⟨2, 0⟩, ⟨(-2), 0⟩, ⟨2, 0⟩, ⟨(-2), 0⟩⟩, -- idx 102
  ⟨⟨2, 0⟩, ⟨(-2), 0⟩, ⟨2, 0⟩, ⟨2, 0⟩⟩, -- idx 103
  ⟨⟨2, 0⟩, ⟨(-1), (-1)⟩, ⟨0, 0⟩, ⟨(-1), 1⟩⟩, -- idx 104
  ⟨⟨2, 0⟩, ⟨(-1), (-1)⟩, ⟨0, 0⟩, ⟨1, (-1)⟩⟩, -- idx 105
  ⟨⟨2, 0⟩, ⟨(-1), 1⟩, ⟨(-1), (-1)⟩, ⟨0, 0⟩⟩, -- idx 106
  ⟨⟨2, 0⟩, ⟨(-1), 1⟩, ⟨1, 1⟩, ⟨0, 0⟩⟩, -- idx 107
  ⟨⟨2, 0⟩, ⟨0, 0⟩, ⟨(-1), 1⟩, ⟨(-1), (-1)⟩⟩, -- idx 108
  ⟨⟨2, 0⟩, ⟨0, 0⟩, ⟨(-1), 1⟩, ⟨1, 1⟩⟩, -- idx 109
  ⟨⟨2, 0⟩, ⟨0, 0⟩, ⟨1, (-1)⟩, ⟨(-1), (-1)⟩⟩, -- idx 110
  ⟨⟨2, 0⟩, ⟨0, 0⟩, ⟨1, (-1)⟩, ⟨1, 1⟩⟩, -- idx 111
  ⟨⟨2, 0⟩, ⟨1, (-1)⟩, ⟨(-1), (-1)⟩, ⟨0, 0⟩⟩, -- idx 112
  ⟨⟨2, 0⟩, ⟨1, (-1)⟩, ⟨1, 1⟩, ⟨0, 0⟩⟩, -- idx 113
  ⟨⟨2, 0⟩, ⟨1, 1⟩, ⟨0, 0⟩, ⟨(-1), 1⟩⟩, -- idx 114
  ⟨⟨2, 0⟩, ⟨1, 1⟩, ⟨0, 0⟩, ⟨1, (-1)⟩⟩, -- idx 115
  ⟨⟨2, 0⟩, ⟨2, 0⟩, ⟨(-2), 0⟩, ⟨(-2), 0⟩⟩, -- idx 116
  ⟨⟨2, 0⟩, ⟨2, 0⟩, ⟨(-2), 0⟩, ⟨2, 0⟩⟩, -- idx 117
  ⟨⟨2, 0⟩, ⟨2, 0⟩, ⟨2, 0⟩, ⟨(-2), 0⟩⟩, -- idx 118
  ⟨⟨2, 0⟩, ⟨2, 0⟩, ⟨2, 0⟩, ⟨2, 0⟩⟩  -- idx 119
]

theorem istarElements_size : istarElements.size = 120 := by decide
theorem istar_index_zero   : istarElements[0]! = QuatZ5.qOne := by decide
theorem istar_index_one    : istarElements[1]! = QuatZ5.qNegOne := by decide

/-- Look up the canonical index (`Fin 120`) of a quaternion in `istarElements`. -/
def findIdx (q : QuatZ5) : Option (Fin 120) :=
  let rec go (i : Nat) (h : i ≤ 120) : Option (Fin 120) :=
    if hi : i < 120 then
      if istarElements[i]! == q then some ⟨i, hi⟩
      else go (i + 1) hi
    else none
  go 0 (by decide)

/-- Canonical `I*` group element indexed by `Fin 120`. -/
structure IStar where
  idx : Fin 120
  deriving DecidableEq, Repr

namespace IStar

def one    : IStar := ⟨⟨0, by decide⟩⟩
def negOne : IStar := ⟨⟨1, by decide⟩⟩

def toQuat (x : IStar) : QuatZ5 := istarElements[x.idx.val]!

/-- Exact closure check: every pairwise product of `istarElements` is divisible by 4
    and lands inside `istarElements` (verified finitely by kernel reduction). -/
def checkClosure : Bool :=
  (List.finRange 120).all fun a =>
    (List.finRange 120).all fun b =>
      let raw := QuatZ5.qMulRaw istarElements[a.val]! istarElements[b.val]!
      raw.qIsDiv4 && (findIdx (QuatZ5.qMul istarElements[a.val]! istarElements[b.val]!)).isSome

theorem istar_closed_under_mul : checkClosure = true := by native_decide

/-- Precomputed 120x120 canonical Cayley table backed by exact `(1/4)Z[√5]^4` multiplication. -/
def mulTable : Array (Fin 120) :=
  Array.ofFn (n := 14400) fun idx =>
    let a : Fin 120 := ⟨idx.val / 120, by omega⟩
    let b : Fin 120 := ⟨idx.val % 120, by omega⟩
    match findIdx (QuatZ5.qMul (toQuat ⟨a⟩) (toQuat ⟨b⟩)) with
    | some c => c
    | none   => ⟨0, by decide⟩

/-- Total multiplication on `I*` backed by the exact precomputed Cayley table. -/
def mul (a b : IStar) : IStar :=
  ⟨mulTable[a.idx.val * 120 + b.idx.val]!⟩

/-- Every element of `I*` has exact unit norm `qNormSq = (16, 0)`. -/
def checkUnitNorm : Bool :=
  (List.finRange 120).all fun a =>
    QuatZ5.qNormSq istarElements[a.val]! == ⟨16, 0⟩

theorem istar_unit_norm : checkUnitNorm = true := by native_decide

/-- Exact group associativity on `I*` (all 120^3 = 1,728,000 triples). -/
def checkAssoc : Bool :=
  (List.finRange 120).all fun a =>
    (List.finRange 120).all fun b =>
      (List.finRange 120).all fun c =>
        mul (mul ⟨a⟩ ⟨b⟩) ⟨c⟩ == mul ⟨a⟩ (mul ⟨b⟩ ⟨c⟩)

theorem mul_assoc_dec : checkAssoc = true := by native_decide

theorem mul_assoc (a b c : IStar) : mul (mul a b) c = mul a (mul b c) := by
  have h := mul_assoc_dec
  simp only [checkAssoc, List.all_eq_true, beq_iff_eq] at h
  exact h a.idx (List.mem_finRange a.idx) b.idx (List.mem_finRange b.idx) c.idx (List.mem_finRange c.idx)

/-- Center `Z(I*) = {0, 1}` (`+1` and `-1` are the unique central elements). -/
def isCentral (a : Fin 120) : Bool :=
  (List.finRange 120).all fun b => mul ⟨a⟩ ⟨b⟩ == mul ⟨b⟩ ⟨a⟩

def checkCenter : Bool :=
  (List.finRange 120).all fun a =>
    isCentral a == (a.val == 0 || a.val == 1)

theorem istar_center_eq_pm_one : checkCenter = true := by native_decide

end IStar

/-- Absorbing 8-state trap extension `I* U {120..127}` (128-state hardware carrier). -/
inductive IStarTrap where
  | elem (x : IStar)
  | trap (code : Fin 8)
  deriving DecidableEq, Repr

namespace IStarTrap

def isTrap : IStarTrap → Bool
  | elem _ => false
  | trap _ => true

def toFin128 : IStarTrap → Fin 128
  | elem x => ⟨x.idx.val, Nat.lt_trans x.idx.isLt (by decide)⟩
  | trap t => ⟨120 + t.val, by omega⟩

/-- Left-biased absorbing trap semigroup product matching `istar_ct_alu.v`. -/
def mul : IStarTrap → IStarTrap → IStarTrap
  | trap t, _      => trap t
  | elem _, trap t => trap t
  | elem a, elem b => elem (IStar.mul a b)

/-- Left trap absorption: any trap on the left is strictly sticky. -/
theorem trap_left_absorb (t : Fin 8) (y : IStarTrap) :
    mul (trap t) y = trap t := rfl

/-- Right trap absorption: multiplying a valid element by a trap yields that trap. -/
theorem trap_right_absorb (x : IStar) (t : Fin 8) :
    mul (elem x) (trap t) = trap t := rfl

/-- Monotonic trap stickiness: once trapped, no subsequent attenuation can escape. -/
theorem trap_sticky_left (x y : IStarTrap) (hx : isTrap x = true) :
    isTrap (mul x y) = true := by
  cases x with
  | elem _ => simp [isTrap] at hx
  | trap t => rfl

theorem trap_sticky_right (x y : IStarTrap) (hy : isTrap y = true) :
    isTrap (mul x y) = true := by
  cases x with
  | trap t => rfl
  | elem a =>
    cases y with
    | elem _ => simp [isTrap] at hy
    | trap t => rfl

/-- Full associativity of the 128-state trap-extended holonomy monoid. -/
theorem mul_assoc (a b c : IStarTrap) :
    mul (mul a b) c = mul a (mul b c) := by
  cases a with
  | trap t => rfl
  | elem xa =>
    cases b with
    | trap t => rfl
    | elem xb =>
      cases c with
      | trap t => simp only [mul]
      | elem xc =>
        simp only [mul]
        exact congrArg elem (IStar.mul_assoc xa xb xc)

end IStarTrap
end VLMath.IStar
