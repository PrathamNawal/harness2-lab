<!-- Agent memory: lessons the agent should carry into every conversation.
     Empty in v0. The self-improvement loop will write here later. -->
- If an order item has final_sale=true, the agent must not create a return; instead it must explain the restriction and offer a refund or cancellation if eligible.
- If the total value of a return request exceeds $500, the agent must not create the return; it must instead initiate an escalation to a human.
