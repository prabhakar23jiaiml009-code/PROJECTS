import { NextResponse } from 'next/server';

export async function POST(req: Request) {
  try {
    const { phone, tokenNumber, patientName, doctorName } = await req.json();

    let formattedPhone = phone.replace(/\D/g, '');
    if (formattedPhone.length === 10) {
      formattedPhone = `+91${formattedPhone}`;
    } else if (!formattedPhone.startsWith('+')) {
      formattedPhone = `+${formattedPhone}`;
    }

    const accountSid = process.env.TWILIO_ACCOUNT_SID;
    const authToken = process.env.TWILIO_AUTH_TOKEN;
    const twilioWhatsappNumber = process.env.TWILIO_WHATSAPP_NUMBER || 'whatsapp:+14155238886';

    if (!accountSid || !authToken) {
      console.log('Twilio credentials missing in .env.local');
      return NextResponse.json({ success: false, message: 'Twilio setup missing' });
    }

    const messageBody = 
`🏥 *MediQueue OPD Ticket*
Hi *${patientName}*,

Your token has been generated!
🎫 *Token No:* #${tokenNumber}
🩺 *Doctor:* ${doctorName}

Track live queue status here:
http://localhost:3000`;

    const response = await fetch(
      `https://api.twilio.com/2010-04-01/Accounts/${accountSid}/Messages.json`,
      {
        method: 'POST',
        headers: {
          'Content-Type': 'application/x-www-form-urlencoded',
          Authorization: 'Basic ' + Buffer.from(`${accountSid}:${authToken}`).toString('base64'),
        },
        body: new URLSearchParams({
          From: twilioWhatsappNumber,
          To: `whatsapp:${formattedPhone}`,
          Body: messageBody,
        }),
      }
    );

    const data = await response.json();

    if (response.ok) {
      return NextResponse.json({ success: true, sid: data.sid });
    } else {
      console.error('Twilio Error:', data);
      return NextResponse.json({ success: false, error: data.message });
    }
  } catch (error: any) {
    return NextResponse.json({ success: false, error: error.message }, { status: 500 });
  }
}
