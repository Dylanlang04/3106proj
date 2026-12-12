
'''
	Args:
		facts: dictionary of initial facts and their membership strengths.
		rules: rules contained in the knowledge base.
	Returns:
		memory: initial and inferred facts with their greatest inferred strengths.
		explanations: rule, antecedent strengths and activation strength for each retained conclusion.
'''
def forward_chain(facts, rules): #lecture slides
	memory = facts.copy()
	explanations = {}
	changed = True
	while changed:
		changed = False
		for rule in rules:
			antecedents = rule["antecedents"]
			consequent = rule["consequent"]
			if not all(fact in memory for fact in antecedents):
				continue

			strength = min(memory[fact] for fact in antecedents)
			strength *= rule.get("weight", 1.0)
			
			previous = memory.get(consequent, 0.0) 
			if strength > previous:
				memory[consequent] = strength
				changed = True
				explanations[consequent] = {
					"rule": rule["name"],
					"antecedents": {
						fact: memory[fact] for fact in antecedents
					},
					"strength": strength
				}
	return memory, explanations