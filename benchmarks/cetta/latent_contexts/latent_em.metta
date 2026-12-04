;; How many latent contexts does a joint table need? Expectation-maximization for latent class models,
;; run on exact tables (no sampling), reports the best KL divergence (bits) from the table to a k-class model.
;; A table is its support, a list of entries (x y z p). A model is a list of classes (w A B C): the class
;; weight and the class's distribution of each variable, a list indexed by value.
;; Run: cetta --lang petta latent_em.metta (a few minutes).

(= (range-from $i $n) (if (>= $i $n) () (cons-atom $i (range-from (+ $i 1) $n))))
(= (sum-list $xs) (foldl-atom $xs 0.0 $a $b (+ $a $b)))
(= (normalize $xs)
   (let $s (sum-list $xs)
     (if (> $s 0.0) (map-atom $xs $x (/ $x $s)) (map-atom $xs $x (/ 1.0 (size-atom $xs))))))
(= (random-dist $n) (normalize (map-atom (range-from 0 $n) $i (random-float 0.05 1.0))))
(= (random-model $k $nx $ny $nz)
   (map-atom (range-from 0 $k) $c ((/ 1.0 $k) (random-dist $nx) (random-dist $ny) (random-dist $nz))))

(= (class-joint $cls $x $y $z)
   (let ($w $A $B $C) $cls (* $w (* (index-atom $A $x) (* (index-atom $B $y) (index-atom $C $z))))))
(= (model-prob $model $x $y $z) (sum-list (map-atom $model $cls (class-joint $cls $x $y $z))))

;; E-step: each entry with its posterior over the classes.
(= (e-step $model $table)
   (map-atom $table $e
     (let ($x $y $z $p) $e ($x $y $z $p (normalize (map-atom $model $cls (class-joint $cls $x $y $z)))))))

;; M-step: class weights and per-class value distributions from the weighted posteriors.
(= (class-mass $R $c)
   (foldl-atom $R 0.0 $acc $r (+ $acc (* (index-atom $r 3) (index-atom (index-atom $r 4) $c)))))
(= (value-mass $R $c $f $v)
   (foldl-atom $R 0.0 $acc $r
     (if (== (index-atom $r $f) $v) (+ $acc (* (index-atom $r 3) (index-atom (index-atom $r 4) $c))) $acc)))
(= (m-dist $R $c $f $n $mass)
   (map-atom (range-from 0 $n) $v (/ (value-mass $R $c $f $v) (max $mass 1.0e-300))))
(= (m-step $R $k $nx $ny $nz)
   (map-atom (range-from 0 $k) $c
     (let $mass (class-mass $R $c)
       ($mass (m-dist $R $c 0 $nx $mass) (m-dist $R $c 1 $ny $mass) (m-dist $R $c 2 $nz $mass)))))

(= (em $model $table $k $nx $ny $nz $iters)
   (if (== $iters 0) $model
     (em (m-step (e-step $model $table) $k $nx $ny $nz) $table $k $nx $ny $nz (- $iters 1))))

(= (kl-bits $model $table)
   (sum-list (map-atom $table $e
     (let ($x $y $z $p) $e (* $p (log-math 2 (/ $p (max (model-prob $model $x $y $z) 1.0e-300))))))))

(= (best-kl $table $k $nx $ny $nz $iters $restarts)
   (foldl-atom (range-from 0 $restarts) 1.0e9 $best $i
     (min $best (kl-bits (em (random-model $k $nx $ny $nz) $table $k $nx $ny $nz $iters) $table))))

;; Three pairwise shared bits: the first variable sees (i, j), the second (j, l), the third (l, i).
(= (triangle-table)
   (collapse (let* (($i (superpose (0 1))) ($j (superpose (0 1))) ($l (superpose (0 1))))
               ((+ (* 2 $i) $j) (+ (* 2 $j) $l) (+ (* 2 $l) $i) 0.125))))
;; One bit shared by all three variables.
(= (shared-table) ((0 0 0 0.5) (1 1 1 0.5)))

!(println! (triangle: (map-atom (range-from 1 10) $k ($k (best-kl (triangle-table) $k 4 4 4 400 20)))))
!(println! (shared-bit: (map-atom (range-from 1 4) $k ($k (best-kl (shared-table) $k 4 4 4 400 20)))))
