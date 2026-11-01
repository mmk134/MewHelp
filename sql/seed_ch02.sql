SET NAMES utf8mb4;
START TRANSACTION;

INSERT INTO conversations (id, user_id, status)
VALUES (1, 'seed-user', '已结束')
ON DUPLICATE KEY UPDATE user_id = VALUES(user_id), status = VALUES(status);

INSERT INTO messages (id, conversation_id, role, content)
VALUES
  (1, 1, 'user', '我想咨询退货政策'),
  (2, 1, 'assistant', '商品签收后 7 天内，在商品完好且不影响二次销售的情况下可申请退货。')
ON DUPLICATE KEY UPDATE content = VALUES(content);

INSERT INTO faq (id, question, answer, category)
VALUES
  (1, '退货政策是什么？', '商品签收后 7 天内，在商品完好、不影响二次销售的情况下可申请退货，具体以审核结果为准。', '售后'),
  (2, '怎么申请换货？', '请在订单详情中提交换货申请，并说明商品问题；客服核实后会告知换货流程。', '售后'),
  (3, '商品保修多久？', '不同商品保修期不同，请提供订单号与商品名称，我们会按商品政策核实。', '售后'),
  (4, '发票怎么开？', '下单时可填写发票信息；已完成的订单可联系客服补充开票申请。', '发票'),
  (5, '一般多久发货？', '现货商品通常在付款后 48 小时内发出，预售商品以商品页说明为准。', '物流'),
  (6, '客服服务时间是什么？', '在线客服服务时间为每天 09:00—23:00，非服务时间可留言。', '服务'),
  (7, '运费怎么算？', '运费按配送地区与商品重量计算，具体金额以结算页显示为准。', '物流')
ON DUPLICATE KEY UPDATE
  question = VALUES(question),
  answer = VALUES(answer),
  category = VALUES(category);

INSERT INTO tickets (ticket_no, conversation_id, description, ticket_type, status)
VALUES ('T20260701001', 1, '示例工单：用户咨询退货政策', '咨询', '已处理')
ON DUPLICATE KEY UPDATE description = VALUES(description), ticket_type = VALUES(ticket_type), status = VALUES(status);

COMMIT;
