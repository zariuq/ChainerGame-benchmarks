;; Appended to ProbMeTTa's lib_prob.metta, whose general prob-goal is renamed prob-goal-raw
;; (../backends/session.py, exact_library). Two additions, neither in ProbMeTTa:

;; ---- Tabling ----
;; A ground goal's BDD is the disjunction of its proofs, built once and stored, so a subgoal shared by
;; many proofs, or negated by naf, is proved once. Goals must be acyclic (no goal depends on itself).
!(bind! &bdd-table (new-space))
(= (tabled-goal? $goal)
   (if (is-ground $goal)
       (case $goal (((naf $_) False) ((neq $_a $_b) False) ($_ True)))
       False))
(= (tabled-bdd $goal)
   (case (once (match &bdd-table (tb $goal $b) $b))
      (($b $b)
       (Empty (let $b (bdd-disjunction (collapse (prob-goal-raw $goal bdd-1)))
                 (progn (add-atom &bdd-table (tb $goal $b)) $b))))))
(= (prob-goal $goal $trace)
   (if (tabled-goal? $goal)
       (let $b (tabled-bdd $goal)
          (if (== $b bdd-0) (empty) (apply-bdd bdd-and $b $trace)))
       (prob-goal-raw $goal $trace)))

;; ---- Memoized weighted model count in log space (added; upstream bdd-wmc recurses without a memo) ----
;; A BDD variable is a probabilistic fact's id, so its probability is read from &prob-facts; each node's
;; count is stored once and shared by every count in the run (the probabilities do not change within it).
;; Counts are natural logarithms, NegInf for 0: evidence over many periods has probability far below the
;; smallest double (1e-800 and less), which a linear count rounds to 0.
!(bind! &wmc-memo (new-space))
(= (ln $x) (log-math 2.718281828459045 $x))
(= (log-add $a $b)
   (if (== $a NegInf) $b
       (if (== $b NegInf) $a
           (if (> $a $b)
               (+ $a (ln (+ 1.0 (exp (- $b $a)))))
               (+ $b (ln (+ 1.0 (exp (- $a $b)))))))))
(= (log-weight $p $logw)
   (if (== $logw NegInf) NegInf (if (<= $p 0) NegInf (+ (ln $p) $logw))))
(= (wmc-log $f)
   (if (is-terminal $f)
       (if (== $f bdd-1) 0.0 NegInf)
       (case (once (match &wmc-memo (wm $f $w) $w))
          (($w $w)
           (Empty (let* (($var (bdd-var $f))
                         ($val (once (match &prob-facts (prob-fact $var $p $_) $p)))
                         ($w (log-add (log-weight (- 1 $val) (wmc-log (bdd-lo $f)))
                                      (log-weight $val (wmc-log (bdd-hi $f))))))
                     (progn (add-atom &wmc-memo (wm $f $w)) $w)))))))
;; P(a | b) from the log counts of a-and-b and of b; nothing when b is impossible (0/0 is no number).
(= (log-ratio $lab $lb)
   (if (== $lb NegInf) (empty) (if (== $lab NegInf) 0.0 (exp (- $lab $lb)))))
