;; A session over standard input and output. Each input line is one call, evaluated in this program's
;; space; its reply is one line, (serve-reply results), with the list of the call's results. Lines a
;; library prints while a call runs come before its reply. The session ends at end of input.
;; The first call usually imports the library the session serves, e.g. (import! &self /path/to/lib).

(= (serve)
   (let $call (readln!)
      (if (== $call end_of_file)
          done
          (progn (println! (serve-reply (collapse (eval $call)))) (serve)))))

!(serve)
