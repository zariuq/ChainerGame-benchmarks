;; PLN learning the rates a world model reads. The session imports lib_pln first.
;;
;; Each rate has a key: (root Pred subj) for a root's base rate, (given name) and (without name) for
;; a learned link's two branches. A key's truth value starts at the weak prior (stv 0.5 0.02) and is
;; revised by the published library's Truth_Revision with one unit of evidence, confidence 1/2, per
;; labelled instance: the value of the root, or of the link's consequent in a case whose antecedent
;; is labelled true (given) or false (without). The world model reads each key's strength.

!(bind! &learned (new-space))

(= (pln-prior-tv) (stv 0.5 0.02))

;; add-atom stores its argument as written, so every computed value is bound by let first.
(= (pln-revise $key $value)
   (let* (($olds (collapse (match &learned (truth $key $tv) $tv)))
          ($old (if (== $olds ()) (pln-prior-tv) (car-atom $olds)))
          ($new (Truth_Revision $old (stv $value 0.5)))
          ($_ (if (== $olds ()) done (remove-atom &learned (truth $key $old)))))
      (add-atom &learned (truth $key $new))))

(= (pln-revise-all $pairs)
   (if (== $pairs ())
       done
       (let* ((($key $value) (car-atom $pairs))
              ($_ (pln-revise $key $value)))
          (pln-revise-all (cdr-atom $pairs)))))

;; every learned key as (key strength confidence)
(= (pln-truths) (collapse (match &learned (truth $key (stv $s $c)) ($key $s $c))))

;; Expected counts (EM): fractional evidence of weight w for a key enters as one revision with
;; confidence w / (w + 1), the library's weight-to-confidence chart, so its weight is w. An EM pass
;; forgets every learned truth (pln-reset) and revises the whole allocation again.
(= (pln-revise-weighted $key $value $conf)
   (let* (($olds (collapse (match &learned (truth $key $tv) $tv)))
          ($old (if (== $olds ()) (pln-prior-tv) (car-atom $olds)))
          ($new (Truth_Revision $old (stv $value $conf)))
          ($_ (if (== $olds ()) done (remove-atom &learned (truth $key $old)))))
      (add-atom &learned (truth $key $new))))
(= (pln-revise-all-weighted $triples)
   (if (== $triples ())
       done
       (let* ((($key $value $conf) (car-atom $triples))
              ($_ (pln-revise-weighted $key $value $conf)))
          (pln-revise-all-weighted (cdr-atom $triples)))))
(= (pln-reset)
   (let $all (collapse (match &learned (truth $k $tv) (truth $k $tv))) (pln-remove-all $all)))
(= (pln-remove-all $xs)
   (if (== $xs ()) done (let* (($x (car-atom $xs)) ($_ (remove-atom &learned $x))) (pln-remove-all (cdr-atom $xs)))))
