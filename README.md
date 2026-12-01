# AMATH-342
Repository for AMATH-342 coursework during the Fall 2026 school term. All code is my own.

## About
This repository not intended to host assignment solutions. Rather, it hosts a library that the assignment code will use.
Therefore, for assignment submissions, submitted code will access files in this library through ```import lib.<FILENAME>```


## TODO
- [ ] Generalize Solver object; ODESolver, RootFinder will inherit from it
- [ ] Rewrite solve_from_partial to call solve() instead of other way round
- [ ] Implement solve() interface
- [ ] Generalize Params -> owned by SolverContext
- [ ] Allow SolverContext to dispatch to appropriate Solver subtype ecosystem classes