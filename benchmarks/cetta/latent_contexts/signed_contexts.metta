;; Seven signed contexts reproduce the binary triangle exactly (Strassen 1969); with weights that cannot cancel,
;; eight are needed: the eight cells of its support form a fooling set. Values: first (i, j) = 2i+j,
;; second (j, l) = 2j+l, third (l, i) = 2l+i. Row t of each table is context t's factor for that variable.
;; Run: cetta --lang petta signed_contexts.metta

(= (left) ((1 0 0 1) (0 0 1 1) (1 0 0 0) (0 0 0 1) (1 1 0 0) (-1 0 1 0) (0 1 0 -1)))
(= (right) ((1 0 0 1) (1 0 0 0) (0 1 0 -1) (-1 0 1 0) (0 0 0 1) (1 1 0 0) (0 0 1 1)))
(= (out) ((1 0 0 1) (0 1 0 -1) (0 0 1 1) (1 1 0 0) (-1 0 1 0) (0 0 0 1) (1 0 0 0)))

(= (signed-sum $x $y $z)
   (foldl-atom (0 1 2 3 4 5 6) 0 $acc $t
     (+ $acc (* (index-atom (index-atom (left) $t) $x)
                (* (index-atom (index-atom (right) $t) $y) (index-atom (index-atom (out) $t) $z))))))
(= (high $v) (if (>= $v 2) 1 0))
(= (triangle $x $y $z)
   (if (and (== (% $x 2) (high $y)) (and (== (% $y 2) (high $z)) (== (% $z 2) (high $x)))) 1 0))

!(println! (cells-where-seven-signed-contexts-differ-from-the-triangle:
  (collapse (let* (($x (superpose (0 1 2 3))) ($y (superpose (0 1 2 3))) ($z (superpose (0 1 2 3))))
              (if (== (signed-sum $x $y $z) (triangle $x $y $z)) (empty) ($x $y $z))))))
(= (row-min $row) (foldl-atom $row 0 $m $v (min $m $v)))
(= (context-min $t)
   (min (row-min (index-atom (left) $t)) (min (row-min (index-atom (right) $t)) (row-min (index-atom (out) $t)))))
!(println! (contexts-with-a-negative-weight:
  (collapse (let $t (superpose (0 1 2 3 4 5 6)) (if (< (context-min $t) 0) $t (empty))))))
